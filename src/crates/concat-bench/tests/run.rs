#[test]
#[ignore = "a run of the whole benchmark; `cargo test -p concat-bench --release --test run -- --ignored --nocapture`"]
fn the_benchmark_runs() {
    let dir = std::env::temp_dir().join("concat-bench-test");
    let options = concat_bench::Options {
        work_dir: dir.join("work"),
        report: dir.join("report.txt"),
        header: "test run".into(),
        quick: std::env::var_os("FULL").is_none(),
        hw_choice: None,
    };
    let report = concat_bench::run(&options, Box::new(|section| eprintln!("# {section}")));
    println!("{report}");
}
