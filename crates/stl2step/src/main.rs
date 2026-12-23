//! Stand-alone command line converter.

use std::process::ExitCode;
use stl2step::surface::Kind;
use stl2step::{convert, stl, Options};

const HELP: &str = "\
Reverse engineer STL meshes into compact STEP files.

Usage: stl2step [options] INPUT.stl...

  -o, --output PATH      output file (one input) or directory
  -t, --tolerance MM     largest accepted deviation; larger values give fewer,
                         cleaner surfaces (default: noise of the file only)
  -a, --max-angle DEG    largest angle between facets of a smooth surface (31)
      --only KINDS       comma separated surface kinds to look for
      --no-construction  do not write axes and centre points
  -q, --quiet            print errors only
  -h, --help             show this text
      --version          show the version";

fn time_stamp() -> String {
    let secs = std::env::var("SOURCE_DATE_EPOCH").ok().and_then(|s| s.parse().ok()).unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
    });
    // civil date from days (Howard Hinnant's algorithm)
    let z = (secs / 86400) as i64 + 719468;
    let era = z / 146097;
    let doe = z % 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}", secs / 3600 % 24, secs / 60 % 60, secs % 60)
}

fn run() -> Result<bool, String> {
    let mut opt = Options { time: time_stamp(), ..Default::default() };
    let (mut inputs, mut output, mut quiet) = (Vec::new(), None, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        let number = |s: String| s.parse::<f64>().map_err(|_| format!("not a number: {s}"));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(true);
            }
            "--version" => {
                println!("{}", env!("CARGO_PKG_VERSION"));
                return Ok(true);
            }
            "-o" | "--output" => output = Some(std::path::PathBuf::from(value()?)),
            "-t" | "--tolerance" => opt.tolerance = Some(number(value()?)?),
            "-a" | "--max-angle" => opt.max_angle = number(value()?)?,
            "--only" => {
                opt.kinds = value()?
                    .split(',')
                    .map(|n| {
                        let n = n.trim();
                        Kind::ALL.into_iter().find(|k| k.name() == n).ok_or(format!("unknown surface kind: {n}"))
                    })
                    .collect::<Result<_, _>>()?
            }
            "--no-construction" => opt.construction = false,
            "-q" | "--quiet" => quiet = true,
            _ if a.starts_with('-') && a.len() > 1 => return Err(format!("unknown option {a}, see --help")),
            _ => inputs.push(std::path::PathBuf::from(a)),
        }
    }
    if inputs.is_empty() {
        return Err("no input file, see --help".into());
    }
    let to_dir = output.as_ref().is_some_and(|o| inputs.len() > 1 || o.is_dir());
    if to_dir {
        std::fs::create_dir_all(output.as_ref().unwrap()).map_err(|e| e.to_string())?;
    }
    let mut ok = true;
    for src in &inputs {
        let dst = match &output {
            Some(o) if to_dir => o.join(src.with_extension("step").file_name().unwrap()),
            Some(o) => o.clone(),
            None => src.with_extension("step"),
        };
        let name = src.file_stem().unwrap_or_default().to_string_lossy();
        let result = std::fs::read(src)
            .map_err(|e| e.to_string())
            .and_then(|d| stl::parse(&d))
            .and_then(|t| convert(&t, &opt, &name))
            .and_then(|r| std::fs::write(&dst, &r.step).map(|_| r).map_err(|e| format!("{}: {e}", dst.display())));
        match result {
            Err(e) => {
                eprintln!("stl2step: {}: {e}", src.display());
                ok = false;
            }
            Ok(r) if !quiet => {
                let p = &r.report;
                println!("{} -> {}", src.display(), dst.display());
                println!("  triangles: {} ({} mesh)", p.triangles, if p.closed { "closed" } else { "open" });
                let list = |v: Vec<String>| if v.is_empty() { "none".into() } else { v.join(", ") };
                println!("  surfaces:  {}", list(p.surfaces.iter().map(|(k, n)| format!("{n} {k}")).collect()));
                if p.single_triangles > 0 {
                    println!("             thereof {} single triangles", p.single_triangles);
                }
                println!("  contours:  {}", list(p.curves.iter().map(|(k, n)| format!("{n} {k}")).collect()));
                p.patterns.iter().for_each(|x| println!("  pattern:   {}", x.label));
                println!("  deviation: {:.2e} (tolerance {:.2e})", p.max_deviation, p.tolerance);
                let t = p.seconds.iter().map(|(k, s)| format!("{k} {s:.2}")).collect::<Vec<_>>().join(", ");
                println!("  seconds:   {:.2} ({t})", p.seconds.iter().map(|s| s.1).sum::<f64>());
            }
            _ => {}
        }
    }
    Ok(ok)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("stl2step: {e}");
            ExitCode::from(2)
        }
    }
}
