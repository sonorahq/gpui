use proc_macro::TokenStream;
use quote::quote;
use syn::{DeriveInput, parse_macro_input};

use crate::get_simple_attribute_field;

pub(crate) fn derive_app_context(input: TokenStream) -> TokenStream {
    let ast = parse_macro_input!(input as DeriveInput);

    let Some(app_variable) = get_simple_attribute_field(&ast, "app") else {
        return quote! {
            compile_error!("Derive must have an #[app] attribute to detect the &mut App field");
        }
        .into();
    };

    let type_name = &ast.ident;
    let (impl_generics, type_generics, where_clause) = ast.generics.split_for_impl();

    let r#gen = quote! {
        impl #impl_generics ::gpui::AppContext for #type_name #type_generics
        #where_clause
        {
            fn read_app<R>(&self, read: impl FnOnce(&::gpui::App) -> R) -> R {
                ::gpui::AppContext::read_app(&*self.#app_variable, read)
            }

            fn update_app<R>(&mut self, update: impl FnOnce(&mut ::gpui::App) -> R) -> R {
                ::gpui::AppContext::update_app(&mut *self.#app_variable, update)
            }
        }

        impl #impl_generics ::std::borrow::Borrow<::gpui::App> for #type_name #type_generics
        #where_clause
        {
            fn borrow(&self) -> &::gpui::App {
                self.#app_variable
            }
        }

        impl #impl_generics ::std::borrow::BorrowMut<::gpui::App> for #type_name #type_generics
        #where_clause
        {
            fn borrow_mut(&mut self) -> &mut ::gpui::App {
                self.#app_variable
            }
        }
    };

    r#gen.into()
}
