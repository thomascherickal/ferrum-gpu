use super::*;
use std::sync::Mutex;

static EXITS: Mutex<Vec<i32>> = Mutex::new(Vec::new());
fn record(code: i32) -> ! {
    EXITS.lock().unwrap().push(code);
    panic!("exit({code})")
}

#[test]
fn the_first_signal_raises_the_flag_and_the_second_exits_130() {
    let flag = AtomicBool::new(false);
    on_signal(&flag, record);
    assert!(flag.load(Ordering::SeqCst) && EXITS.lock().unwrap().is_empty());
    assert!(std::panic::catch_unwind(|| on_signal(&flag, record)).is_err());
    assert_eq!(*EXITS.lock().unwrap(), vec![130]);
}

#[test]
fn an_installed_handler_raises_the_flag() {
    let flag = Arc::new(AtomicBool::new(false));
    let mut err = Vec::new();
    install_with(
        &flag,
        Box::new(|h| {
            h();
            Ok(())
        }),
        &mut err,
    );
    assert!(flag.load(Ordering::SeqCst) && err.is_empty());
}

#[test]
fn a_failing_install_warns_and_does_not_abort() {
    let flag = Arc::new(AtomicBool::new(false));
    let mut err = Vec::new();
    install_with(&flag, Box::new(|_| Err("no signals here".into())), &mut err);
    let text = String::from_utf8(err).unwrap();
    assert!(
        text.contains("will not save a checkpoint: no signals here"),
        "{text}"
    );
    assert!(!flag.load(Ordering::SeqCst));
}

#[test]
fn exit_codes_are_0_for_success_2_for_errors_and_130_when_interrupted() {
    let flag = AtomicBool::new(false);
    let mut err = Vec::new();
    assert_eq!(exit_code(&flag, Ok(()), &mut err), 0);
    assert_eq!(exit_code(&flag, Err("boom".into()), &mut err), 2);
    assert_eq!(String::from_utf8(err.clone()).unwrap(), "boom\n");
    flag.store(true, Ordering::SeqCst);
    err.clear();
    assert_eq!(exit_code(&flag, Err("cancelled".into()), &mut err), 130);
    assert!(String::from_utf8(err).unwrap().contains("Ctrl-C"));
}

#[test]
fn a_registration_error_is_described_by_its_own_text() {
    assert_eq!(
        describe(ctrlc::Error::MultipleHandlers),
        ctrlc::Error::MultipleHandlers.to_string()
    );
}
