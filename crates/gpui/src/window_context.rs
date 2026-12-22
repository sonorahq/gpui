use crate::{AnyWindowHandle, App, AppContext, Context, Entity, Focusable, Render, Window};

/// Scoped access to an application and an associated window.
pub trait WindowContext: AppContext {
    /// The result type for window operations.
    type Result<T>;

    /// Returns the handle of the window associated with this context.
    fn window_handle(&self) -> AnyWindowHandle;

    /// Runs an update in the window returned by [`Self::window_handle`].
    fn update_context_window<R>(
        &mut self,
        update: impl FnOnce(&mut Window, &mut App) -> R,
    ) -> Self::Result<R>;

    /// Updates an entity with its window. For handle-based contexts this is
    /// the entity's current window, which may differ from [`Self::window_handle`].
    fn update_window_entity<T: 'static, R>(
        &mut self,
        entity: &Entity<T>,
        update: impl FnOnce(&mut T, &mut Window, &mut Context<T>) -> R,
    ) -> Self::Result<R>;

    /// Creates an entity in the context's window.
    fn new_window_entity<T: 'static>(
        &mut self,
        build_entity: impl FnOnce(&mut Window, &mut Context<T>) -> T,
    ) -> Self::Result<Entity<T>> {
        self.update_context_window(|window, cx| cx.new(|cx| build_entity(window, cx)))
    }

    /// Replaces the root view of the context's window.
    fn replace_root_view<V: 'static + Render>(
        &mut self,
        build_view: impl FnOnce(&mut Window, &mut Context<V>) -> V,
    ) -> Self::Result<Entity<V>> {
        self.update_context_window(|window, cx| window.replace_root(cx, build_view))
    }

    /// Focuses an entity in the context's window.
    fn focus<V: Focusable>(&mut self, entity: &Entity<V>) -> Self::Result<()> {
        self.update_context_window(|window, cx| entity.focus_handle(cx).focus(window, cx))
    }
}
