use gpui::{PlatformKeyboardLayout, SharedString};

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) enum ImeInput {
    InsertText(String),
    CommitOnPointerPress(String),
    SetMarkedText(String, Option<std::ops::Range<usize>>),
    UnmarkText,
    DeleteText,
    /// Empties the marked text, and leaves a field without any alone.
    #[cfg(feature = "x11")]
    ClearMarkedText,
}

#[cfg(any(feature = "wayland", feature = "x11"))]
impl ImeInput {
    /// An empty XIM preedit can arrive after a pointer press has ended the
    /// composition. The field may have a selection by then, which an empty
    /// `SetMarkedText` would delete.
    #[cfg(feature = "x11")]
    pub(crate) fn from_xim_preedit(text: String) -> Self {
        if text.is_empty() {
            Self::ClearMarkedText
        } else {
            Self::SetMarkedText(text, None)
        }
    }

    pub(crate) fn dispatch(self, handler: &mut gpui::PlatformInputHandler) {
        match self {
            Self::InsertText(text) => handler.replace_text_in_range(None, &text),
            Self::CommitOnPointerPress(text) => handler.commit_text_on_pointer_press(&text),
            Self::SetMarkedText(text, selection) => {
                handler.replace_and_mark_text_in_range(None, &text, selection);
            }
            Self::UnmarkText => handler.unmark_text(),
            Self::DeleteText => {
                if let Some(marked) = handler.marked_text_range() {
                    handler.replace_text_in_range(Some(marked), "");
                }
            }
            #[cfg(feature = "x11")]
            Self::ClearMarkedText => {
                if handler.marked_text_range().is_some() {
                    handler.replace_and_mark_text_in_range(None, "", None);
                }
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct LinuxKeyboardLayout {
    name: SharedString,
}

impl PlatformKeyboardLayout for LinuxKeyboardLayout {
    fn id(&self) -> &str {
        &self.name
    }

    fn name(&self) -> &str {
        &self.name
    }
}

impl LinuxKeyboardLayout {
    pub(crate) fn new(name: SharedString) -> Self {
        Self { name }
    }
}

#[cfg(all(test, feature = "x11"))]
mod tests {
    use super::ImeInput;
    use gpui::{
        App, Bounds, Empty, InputHandler, Pixels, PlatformInputHandler, Point, TestAppContext,
        UTF16Selection, Window,
    };
    use std::{cell::RefCell, ops::Range, rc::Rc};

    /// An ASCII field, so that bytes and UTF-16 units agree.
    #[derive(Clone, Debug, PartialEq)]
    struct Field {
        text: String,
        selected: Range<usize>,
        marked: Option<Range<usize>>,
    }

    #[derive(Debug, PartialEq)]
    enum Edit {
        Replace,
        ReplaceAndMark,
    }

    #[derive(Clone)]
    struct Handler {
        field: Rc<RefCell<Field>>,
        edits: Rc<RefCell<Vec<Edit>>>,
    }

    impl Handler {
        fn replace(&self, range: Option<Range<usize>>, text: &str, mark: bool) {
            let mut field = self.field.borrow_mut();
            let range = range
                .or(field.marked.take())
                .unwrap_or(field.selected.clone());
            field.text.replace_range(range.clone(), text);
            let end = range.start + text.len();
            field.selected = end..end;
            field.marked = (mark && !text.is_empty()).then_some(range.start..end);
        }
    }

    impl InputHandler for Handler {
        fn selected_text_range(
            &mut self,
            _: bool,
            _: &mut Window,
            _: &mut App,
        ) -> Option<UTF16Selection> {
            Some(UTF16Selection {
                range: self.field.borrow().selected.clone(),
                reversed: false,
            })
        }

        fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
            self.field.borrow().marked.clone()
        }

        fn text_for_range(
            &mut self,
            range: Range<usize>,
            _: &mut Option<Range<usize>>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<String> {
            self.field.borrow().text.get(range).map(Into::into)
        }

        fn replace_text_in_range(
            &mut self,
            range: Option<Range<usize>>,
            text: &str,
            _: &mut Window,
            _: &mut App,
        ) {
            self.edits.borrow_mut().push(Edit::Replace);
            self.replace(range, text, false);
        }

        fn replace_and_mark_text_in_range(
            &mut self,
            range: Option<Range<usize>>,
            text: &str,
            _: Option<Range<usize>>,
            _: &mut Window,
            _: &mut App,
        ) {
            self.edits.borrow_mut().push(Edit::ReplaceAndMark);
            self.replace(range, text, true);
        }

        fn unmark_text(&mut self, _: &mut Window, _: &mut App) {
            self.field.borrow_mut().marked = None;
        }

        fn bounds_for_range(
            &mut self,
            _: Range<usize>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<Bounds<Pixels>> {
            None
        }

        fn character_index_for_point(
            &mut self,
            _: Point<Pixels>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<usize> {
            None
        }
    }

    fn handler(cx: &mut TestAppContext, field: Field) -> (PlatformInputHandler, Handler) {
        let handler = Handler {
            field: Rc::new(RefCell::new(field)),
            edits: Rc::default(),
        };
        let window = cx.add_window(|_, _| Empty);
        let cx = window
            .update(cx, |_, window, cx| window.to_async(cx))
            .unwrap();
        (
            PlatformInputHandler::new(cx, Box::new(handler.clone())),
            handler,
        )
    }

    fn composing() -> Field {
        Field {
            text: "kanaABCDE".into(),
            selected: 4..4,
            marked: Some(0..4),
        }
    }

    #[gpui::test]
    fn clearing_the_preedit_after_a_press_keeps_the_selection(cx: &mut TestAppContext) {
        let (mut platform, handler) = handler(cx, composing());
        // A shift-click while composing: the press unmarks, the click selects,
        // and then the input method's answer to the reset arrives.
        ImeInput::UnmarkText.dispatch(&mut platform);
        handler.field.borrow_mut().selected = 4..9;
        ImeInput::from_xim_preedit(String::new()).dispatch(&mut platform);
        let expected = Field {
            text: "kanaABCDE".into(),
            selected: 4..9,
            marked: None,
        };
        assert_eq!(*handler.field.borrow(), expected);
        assert_eq!(*handler.edits.borrow(), []);
    }

    /// Fields may report `replace_text_in_range` as an edit of the document,
    /// which cancelling a composition is not.
    #[gpui::test]
    fn clearing_the_preedit_removes_the_marked_text(cx: &mut TestAppContext) {
        let (mut platform, handler) = handler(cx, composing());
        ImeInput::from_xim_preedit("kan".into()).dispatch(&mut platform);
        assert_eq!(handler.field.borrow().marked, Some(0..3));
        ImeInput::from_xim_preedit(String::new()).dispatch(&mut platform);
        let expected = Field {
            text: "ABCDE".into(),
            selected: 0..0,
            marked: None,
        };
        assert_eq!(*handler.field.borrow(), expected);
        assert_eq!(
            *handler.edits.borrow(),
            [Edit::ReplaceAndMark, Edit::ReplaceAndMark]
        );
    }
}
