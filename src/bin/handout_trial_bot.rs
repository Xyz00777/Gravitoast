//! Trial entrypoint: one active handout bot and passive dummy opponents.

use std::env;

use newtonwars_bot::bot::{parse_cli_args, run};

const REAL_BOT_NAME_ENV: &str = "NW_REAL_BOT";
const DEFAULT_REAL_BOT: &str = "TrialBot01";

fn main() {
    let mut args: Vec<String> = env::args().collect();
    let name = args
        .iter()
        .position(|a| a == "--name")
        .and_then(|idx| args.get(idx + 1))
        .map(String::as_str);
    let real_name = env::var(REAL_BOT_NAME_ENV).unwrap_or_else(|_| DEFAULT_REAL_BOT.to_string());
    if name != Some(real_name.as_str()) {
        args.push("--dummy".to_string());
    }
    let opts = match parse_cli_args(&args, false) {
        Ok(o) => o,
        Err(code) => std::process::exit(code),
    };
    if let Err(err) = run(opts) {
        println!("server connection ended; discarding session data: {err}");
        std::process::exit(1);
    }
}
