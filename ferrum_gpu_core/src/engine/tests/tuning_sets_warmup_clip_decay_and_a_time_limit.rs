use super::*;

#[test]
fn tuning_sets_warmup_clip_decay_and_a_time_limit() {
    let d = Tuning::default();
    assert_eq!(
        (d.warmup_for(40), d.warmup_for(5), d.warmup_for(900)),
        (4, 1, 20)
    );
    let t = Tuning {
        warmup: Some(0),
        clip: 0.0,
        weight_decay: 0.0,
        max_seconds: 0.0,
    };
    let mut s = spec(10);
    s.tuning = t;
    let progress = shared();
    let mut lrs = Vec::new();
    run_training(&s, &progress, &mut |_, _, _, cfg| {
        assert_eq!((cfg.clip, cfg.adam.weight_decay), (0.0, 0.0));
        lrs.push(cfg.adam.lr);
        Ok(StepStats {
            loss: 1.0,
            grad_norm: 1.0,
        })
    })
    .unwrap();
    assert!(
        lrs[0] > 0.0097 && lrs[0] > lrs[1],
        "no warmup: decay from step one {lrs:?}"
    );
    for bad in [
        Tuning { clip: -1.0, ..d },
        Tuning {
            clip: f32::NAN,
            ..d
        },
        Tuning {
            weight_decay: 1.0,
            ..d
        },
        Tuning {
            max_seconds: -1.0,
            ..d
        },
        Tuning {
            max_seconds: f64::INFINITY,
            ..d
        },
    ] {
        let mut s = spec(10);
        s.tuning = bad;
        assert!(s.validate(&preset("tiny").unwrap()).is_err(), "{bad:?}");
    }
    let mut s = spec(10);
    s.tokens[0] = 999;
    let e = s.validate(&preset("tiny").unwrap()).unwrap_err();
    assert!(e.contains("outside the vocabulary"), "{e}");
}
