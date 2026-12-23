use std::{ffi::c_void, mem, ptr};

use futures::channel::mpsc;
use gpui::PowerMode;
use windows::{
    Win32::{
        Foundation::HMODULE,
        System::{
            LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW},
            Power::{
                EFFECTIVE_POWER_MODE, EFFECTIVE_POWER_MODE_CALLBACK, EFFECTIVE_POWER_MODE_V1,
                EffectivePowerModeBalanced, EffectivePowerModeBatterySaver,
                EffectivePowerModeBetterBattery, EffectivePowerModeHighPerformance,
                EffectivePowerModeMaxPerformance,
            },
        },
    },
    core::{HRESULT, Owned, s, w},
};

type Register = unsafe extern "system" fn(
    u32,
    EFFECTIVE_POWER_MODE_CALLBACK,
    *const c_void,
    *mut *mut c_void,
) -> HRESULT;
type Unregister = unsafe extern "system" fn(*const c_void) -> HRESULT;

pub(super) struct Registration {
    library: Owned<HMODULE>,
    unregister: Unregister,
    handle: *mut c_void,
    sender: *mut mpsc::UnboundedSender<PowerMode>,
}

impl Registration {
    pub(super) fn subscribe() -> Option<(Self, mpsc::UnboundedReceiver<PowerMode>)> {
        // SAFETY: Load a system DLL by name and own the resulting reference. These
        // exports only exist starting with Windows 10 1809.
        let library = unsafe {
            Owned::new(LoadLibraryExW(w!("powrprof.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?)
        };
        // SAFETY: The signatures match powersetting.h. The registration keeps
        // the DLL loaded through the final call to unregister.
        let (register, unregister) = unsafe {
            let register = GetProcAddress(
                *library,
                s!("PowerRegisterForEffectivePowerModeNotifications"),
            )?;
            let unregister = GetProcAddress(
                *library,
                s!("PowerUnregisterFromEffectivePowerModeNotifications"),
            )?;
            (
                mem::transmute::<unsafe extern "system" fn() -> isize, Register>(register),
                mem::transmute::<unsafe extern "system" fn() -> isize, Unregister>(unregister),
            )
        };
        Self::register(library, register, unregister)
    }

    fn register(
        library: Owned<HMODULE>,
        register: Register,
        unregister: Unregister,
    ) -> Option<(Self, mpsc::UnboundedReceiver<PowerMode>)> {
        let (sender, changes) = mpsc::unbounded();
        let sender = Box::into_raw(Box::new(sender));
        let mut handle = ptr::null_mut();
        // SAFETY: The context stays allocated until unregistration drains all
        // callbacks. V1 tracks saver and slider states without game/VR overrides.
        let result = unsafe {
            register(
                EFFECTIVE_POWER_MODE_V1,
                Some(changed),
                sender.cast(),
                &mut handle,
            )
        };
        if let Err(error) = result.ok() {
            // SAFETY: Failed registration does not retain the context.
            unsafe { drop(Box::from_raw(sender)) };
            log::warn!("Failed to register for effective power mode changes: {error}");
            return None;
        }
        let registration = Self {
            library,
            unregister,
            handle,
            sender,
        };
        if handle.is_null() {
            // A successful registration without a handle cannot be safely revoked.
            mem::forget(registration);
            return None;
        }
        Some((registration, changes))
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        // SAFETY: This handle is owned by this registration. On success Windows
        // has waited for all callbacks, so the sender can be reclaimed exactly once.
        unsafe {
            if let Err(error) = (self.unregister)(self.handle).ok() {
                log::warn!("Failed to unregister effective power mode changes: {error}");
                mem::forget(mem::take(&mut self.library));
                return;
            }
            drop(Box::from_raw(self.sender));
        }
    }
}

unsafe extern "system" fn changed(mode: EFFECTIVE_POWER_MODE, context: *const c_void) {
    // SAFETY: Registration passes a live, shared sender as its context.
    let Some(sender) = (unsafe { context.cast::<mpsc::UnboundedSender<PowerMode>>().as_ref() })
    else {
        return;
    };
    #[expect(non_upper_case_globals, reason = "Windows SDK constants")]
    let mode = match mode {
        EffectivePowerModeBatterySaver => PowerMode::LowPower,
        EffectivePowerModeBetterBattery | EffectivePowerModeBalanced => PowerMode::Balanced,
        EffectivePowerModeHighPerformance | EffectivePowerModeMaxPerformance => {
            PowerMode::HighPower
        }
        _ => PowerMode::Unknown,
    };
    sender.unbounded_send(mode).ok();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::WindowsPlatform;
    use gpui::Platform as _;
    use std::{cell::RefCell, rc::Rc};
    use windows::Win32::{
        Foundation::S_OK,
        UI::WindowsAndMessaging::{DispatchMessageW, MSG, PM_REMOVE, PeekMessageW},
    };

    unsafe extern "system" fn register(
        version: u32,
        callback: EFFECTIVE_POWER_MODE_CALLBACK,
        context: *const c_void,
        handle: *mut *mut c_void,
    ) -> HRESULT {
        let Some(callback) = callback.filter(|_| version == EFFECTIVE_POWER_MODE_V1) else {
            return windows::Win32::Foundation::E_INVALIDARG;
        };
        // SAFETY: Registration supplies a writable handle and live context.
        unsafe {
            *handle = context.cast_mut();
            callback(EffectivePowerModeBatterySaver, context);
            callback(EffectivePowerModeBalanced, context);
        }
        S_OK
    }

    unsafe extern "system" fn unregister(handle: *const c_void) -> HRESULT {
        // SAFETY: Simulate the last in-flight callback before unregistration returns.
        unsafe { changed(EffectivePowerModeBalanced, handle) };
        S_OK
    }

    #[test]
    fn effective_power_mode_changes() {
        let platform = WindowsPlatform::new(true).unwrap();
        let (registration, changes) =
            Registration::register(Owned::default(), register, unregister).unwrap();
        let context = registration.handle;
        platform
            .inner
            .monitor_power_mode(Some((registration, changes)));
        assert_eq!(platform.power_mode(), PowerMode::Balanced);

        let modes = Rc::new(RefCell::new(Vec::new()));
        platform.on_power_mode_change(Box::new({
            let modes = modes.clone();
            let inner = Rc::downgrade(&platform.inner);
            move || {
                modes
                    .borrow_mut()
                    .push(inner.upgrade().unwrap().state.power_mode.get())
            }
        }));
        assert!(platform.power_saving_notification.borrow().is_none());
        for mode in [
            EffectivePowerModeBalanced,
            EffectivePowerModeBatterySaver,
            EffectivePowerModeBetterBattery,
            EffectivePowerModeHighPerformance,
            EffectivePowerModeMaxPerformance,
            EFFECTIVE_POWER_MODE(-1),
        ] {
            // SAFETY: The platform owns the registration through this loop.
            unsafe { changed(mode, context) };
        }
        assert!(modes.borrow().is_empty());
        let mut message = MSG::default();
        // SAFETY: Dispatch only messages removed from this thread's queue.
        unsafe {
            while PeekMessageW(&mut message, None, 0, 0, PM_REMOVE).as_bool() {
                DispatchMessageW(&message);
            }
        }
        assert_eq!(
            *modes.borrow(),
            [
                PowerMode::LowPower,
                PowerMode::Balanced,
                PowerMode::HighPower,
                PowerMode::Unknown
            ]
        );
        assert_eq!(platform.power_mode(), PowerMode::Unknown);
    }

    #[test]
    fn effective_power_mode_unregister_drains_callbacks() {
        let (registration, mut changes) =
            Registration::register(Owned::default(), register, unregister).unwrap();
        assert_eq!(changes.try_recv(), Ok(PowerMode::LowPower));
        assert_eq!(changes.try_recv(), Ok(PowerMode::Balanced));
        drop(registration);
        assert_eq!(changes.try_recv(), Ok(PowerMode::Balanced));
        assert_eq!(changes.try_recv(), Err(mpsc::TryRecvError::Closed));
    }
}
