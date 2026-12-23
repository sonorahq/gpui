use proc_macro::TokenStream;
use quote::quote;
use syn::{DeriveInput, parse_macro_input};

use crate::get_simple_attribute_field;

pub(crate) fn derive_window_context(input: TokenStream) -> TokenStream {
    let ast = parse_macro_input!(input as DeriveInput);

    let Some(window_variable) = get_simple_attribute_field(&ast, "window") else {
        return quote! {
            compile_error!("Derive must have a #[window] attribute to detect the &mut Window field");
        }
        .into();
    };

    let Some(app_variable) = get_simple_attribute_field(&ast, "app") else {
        return quote! {
            compile_error!("Derive must have a #[app] attribute to detect the &mut App field");
        }
        .into();
    };

    let type_name = &ast.ident;
    let (impl_generics, type_generics, where_clause) = ast.generics.split_for_impl();

    let r#gen = quote! {
        impl #impl_generics ::gpui::WindowContext for #type_name #type_generics
        #where_clause
        {
            type Result<T> = T;

            fn window_handle(&self) -> ::gpui::AnyWindowHandle {
                self.#window_variable.window_handle()
            }

            fn update_context_window<R>(
                &mut self,
                update: impl FnOnce(&mut ::gpui::Window, &mut ::gpui::App) -> R,
            ) -> R {
                update(self.#window_variable, self.#app_variable)
            }

            fn update_window_entity<T: 'static, R>(
                &mut self,
                entity: &::gpui::Entity<T>,
                update: impl FnOnce(&mut T, &mut ::gpui::Window, &mut ::gpui::Context<T>) -> R,
            ) -> R {
                ::gpui::AppContext::update_entity(self.#app_variable, entity, |entity, cx| {
                    update(entity, self.#window_variable, cx)
                })
            }
        }
    };

    r#gen.into()
}
