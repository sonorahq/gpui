use crate::App;
use std::{
    cell::{Cell, RefCell},
    fmt,
    mem::DropGuard,
    panic::Location,
    rc::Rc,
};

use super::AppResources;

/// External access to the application. Only shutdown manages its own effects.
pub(crate) struct AppCell {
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
        let _trace = trace_borrow();
        Ok(read(&app))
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
        self.check_available()?;
        let attempted = (Location::caller(), "mutable");
        let mut app = self
            .app
            .try_borrow_mut()
            .map_err(|_| AppAccessError::Borrowed {
                attempted,
                origin: self.borrow_origin.get(),
            })?;
        self.borrow_origin.set(Some(attempted));
        let _trace = trace_borrow();
        Ok(f(&mut app))
    }

    fn check_available(&self) -> Result<(), AppAccessError> {
        if self.resources.quitting.get() {
            return Err(AppAccessError::Quitting);
        }
        Ok(())
    }
}

fn trace_borrow() -> Option<impl Drop> {
    option_env!("TRACK_THREAD_BORROWS")?;
    let thread_id = std::thread::current().id();
    eprintln!("borrowed {thread_id:?}");
    Some(DropGuard::new(thread_id, |thread_id| {
        eprintln!("dropped borrow from {thread_id:?}");
    }))
}
