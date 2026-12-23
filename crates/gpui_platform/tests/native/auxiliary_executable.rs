use crate::test;
use gpui::AsyncApp;

#[test]
async fn auxiliary_executable_is_beside_the_application(cx: &mut AsyncApp) {
    let exe = std::env::current_exe().unwrap();
    let name = exe.file_name().unwrap().to_str().unwrap();
    cx.update(|cx| {
        assert_eq!(cx.path_for_auxiliary_executable(name).unwrap(), exe);
        #[cfg(target_os = "windows")]
        assert_eq!(
            cx.path_for_auxiliary_executable(name.strip_suffix(".exe").unwrap())
                .unwrap(),
            exe
        );
        for invalid in [
            "",
            "..",
            "../helper",
            "subdir/helper",
            "/helper",
            "bad\0name",
        ] {
            assert!(cx.path_for_auxiliary_executable(invalid).is_err());
        }
    });
}
