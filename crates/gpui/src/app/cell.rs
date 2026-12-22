use crate::App;
use std::{
    cell::{Cell, Ref, RefCell, RefMut},
    fmt,
    panic::Location,
    rc::Rc,
};

use super::AppResources;

/// External access to the application. Only shutdown manages its own effects.
#[doc(hidden)]
pub struct AppCell {
    app: RefCell<App>,
    pub(super) resources: AppResources,
    borrow_origin: Cell<Option<BorrowOrigin>>,
}

type BorrowOrigin = (&'static Location<'static>, &'static str);

/// Why a scoped application read or update could not start.
pub enum AppAccessError {
    /// The last strong application handle was dropped.
    Released,
    /// The application is waiting for its shutdown futures.
    Quitting,
    /// Another read or update holds an incompatible borrow.
    #[non_exhaustive]
    Borrowed {
        /// Location and kind of the attempted borrow.
        attempted: BorrowOrigin,
        /// First borrow in the conflicting group, if known.
        origin: Option<BorrowOrigin>,
    },
}

impl fmt::Display for AppAccessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ((attempted, kind), origin) = match self {
            Self::Released => return formatter.write_str("app was released"),
            Self::Quitting => return formatter.write_str("app is quitting"),
            Self::Borrowed { attempted, origin } => (attempted, origin),
        };
        write!(
            formatter,
            "RefCell already borrowed: attempted {kind} App borrow at {attempted}; "
        )?;
        match origin {
            Some((origin, existing_kind)) => write!(
                formatter,
                "existing {existing_kind} borrow group began at {origin}"
            ),
            None => write!(formatter, "origin unavailable"),
        }
    }
}

impl fmt::Debug for AppAccessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, formatter)
    }
}

impl std::error::Error for AppAccessError {}

impl AppCell {
    pub(super) fn new(app: App) -> Self {
        Self {
            resources: app.resources.clone(),
            app: RefCell::new(app),
            borrow_origin: Cell::new(None),
        }
    }

    #[track_caller]
    pub(crate) fn read<R>(&self, read: impl FnOnce(&App) -> R) -> R {
        self.try_read(read).unwrap()
    }

    #[track_caller]
    pub(crate) fn try_read<R>(&self, read: impl FnOnce(&App) -> R) -> Result<R, AppAccessError> {
        let app = self.try_borrow()?;
        Ok(read(&app))
    }

    #[doc(hidden)]
    #[track_caller]
    pub fn borrow(&self) -> AppRef<'_> {
        self.try_borrow().unwrap()
    }

    #[track_caller]
    fn try_borrow(&self) -> Result<AppRef<'_>, AppAccessError> {
        self.check_available()?;
        let attempted = (Location::caller(), "shared");
        let starts_borrow_group = self.app.try_borrow_mut().is_ok();
        let app = self
            .app
            .try_borrow()
            .map_err(|_| AppAccessError::Borrowed {
                attempted,
                origin: self.borrow_origin.get(),
            })?;
        if starts_borrow_group {
            self.borrow_origin.set(Some(attempted));
        }
        trace_borrow("borrowed");
        Ok(AppRef(app))
    }

    #[track_caller]
    pub(crate) fn update<R>(&self, update: impl FnOnce(&mut App) -> R) -> R {
        self.try_update(update).unwrap()
    }

    #[track_caller]
    pub(crate) fn try_update<R>(
        &self,
        update: impl FnOnce(&mut App) -> R,
    ) -> Result<R, AppAccessError> {
        self.try_with_mut(|cx| cx.update(update))
    }

    #[track_caller]
    pub(super) fn try_shutdown(&self) -> bool {
        self.try_with_mut(App::shutdown).is_ok()
    }

    pub(crate) fn callback(
        self: &Rc<Self>,
        mut update: impl FnMut(&mut App) + 'static,
    ) -> Box<dyn FnMut()> {
        let app = Rc::downgrade(self);
        Box::new(move || {
            if let Some(app) = app.upgrade() {
                app.update(&mut update);
            }
        })
    }

    #[track_caller]
    fn try_with_mut<R>(&self, f: impl FnOnce(&mut App) -> R) -> Result<R, AppAccessError> {
        let mut app = self.try_borrow_exclusive()?;
        Ok(f(&mut app))
    }

    #[doc(hidden)]
    #[track_caller]
    pub fn borrow_mut(&self) -> AppRefMut<'_> {
        self.try_borrow_exclusive().unwrap()
    }

    #[doc(hidden)]
    #[track_caller]
    pub fn try_borrow_mut(&self) -> anyhow::Result<AppRefMut<'_>> {
        Ok(self.try_borrow_exclusive()?)
    }

    #[track_caller]
    fn try_borrow_exclusive(&self) -> Result<AppRefMut<'_>, AppAccessError> {
        self.check_available()?;
        let attempted = (Location::caller(), "mutable");
        let app = self
            .app
            .try_borrow_mut()
            .map_err(|_| AppAccessError::Borrowed {
                attempted,
                origin: self.borrow_origin.get(),
            })?;
        self.borrow_origin.set(Some(attempted));
        trace_borrow("borrowed");
        Ok(AppRefMut(app))
    }

    fn check_available(&self) -> Result<(), AppAccessError> {
        if self.resources.quitting.get() {
            return Err(AppAccessError::Quitting);
        }
        Ok(())
    }
}

#[doc(hidden)]
#[derive(derive_more::Deref)]
pub struct AppRef<'a>(Ref<'a, App>);

impl Drop for AppRef<'_> {
    fn drop(&mut self) {
        trace_borrow("dropped borrow from");
    }
}

#[doc(hidden)]
#[derive(derive_more::Deref, derive_more::DerefMut)]
pub struct AppRefMut<'a>(RefMut<'a, App>);

impl Drop for AppRefMut<'_> {
    fn drop(&mut self) {
        trace_borrow("dropped borrow from");
    }
}

fn trace_borrow(event: &str) {
    if option_env!("TRACK_THREAD_BORROWS").is_some() {
        eprintln!("{event} {:?}", std::thread::current().id());
    }
}
