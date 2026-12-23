//! GPU-Zeit je Kernelstart.

use kw_ir::{Graph, Ty};
use kw_passes::{Options, estimate, lower_fixed};
use kw_runtime::{Backend, Call, Executable, Metal};
use kw_search::{Stopwatch, index_limit, median, values};
use std::fmt::Write;

const ROUNDS: usize = 9;

/// `fixed`: Eingaben, die zwischen zwei Laeufen gleich bleiben.
pub fn profile(g: &Graph, fixed: &[usize], options: Options) -> Result<String, String> {
    let device = Metal::new().map_err(|e| e.to_string())?;
    let p = lower_fixed(g, fixed, options).map_err(|e| e.to_string())?;
    let e = Executable::new(&device, p).map_err(|e| e.to_string())?;
    let p = e.program();
    let alloc = |t: &Ty| {
        let bytes = t.shape.numel() as usize * t.dtype.size_bytes();
        device.alloc(bytes).map_err(|e| e.to_string())
    };
    let mut inputs = Vec::new();
    for t in &p.inputs {
        let mut b = alloc(t)?;
        let data = values(t, index_limit(g));
        device.upload(&mut b, &data).map_err(|e| e.to_string())?;
        inputs.push(b);
    }
    let outputs: Vec<_> = p.outputs.iter().map(alloc).collect::<Result<_, _>>()?;
    let calls = e
        .calls(&inputs, &outputs, true)
        .map_err(|e| e.to_string())?;
    // Einmal ganz, damit jeder Kernel gueltige Zwischenergebnisse liest.
    device.run(&calls).map_err(|e| e.to_string())?;
    let mut out = String::from("Start Kernel  gemessen/us  Minimum/us  geschaetzt/us  Puffer\n");
    let mut total = [0.0; 3];
    for (i, (call, l)) in calls.iter().zip(&p.launches).enumerate() {
        let one = std::slice::from_ref(call);
        let times = Stopwatch::default().time(&device, one);
        let times = times.map_err(|e| e.to_string())?.concat();
        let min = times.iter().copied().fold(f64::INFINITY, f64::min);
        let median = median(&times);
        let guess = estimate(&p.kernels[l.kernel]);
        let once = i < p.prepared;
        for (t, x) in total.iter_mut().zip([median, min, guess]) {
            *t += if once { 0.0 } else { x * 1e6 };
        }
        let args: Vec<String> = l
            .args
            .iter()
            .map(|&b| format!("{}[{}]", p.buffers[b].dtype, p.buffers[b].len))
            .collect();
        let (median, min, guess) = (median * 1e6, min * 1e6, guess * 1e6);
        let row = format!("{median:>12.2} {min:>11.2} {guess:>14.2}");
        let note = if once { "einmal: " } else { "" };
        writeln!(
            out,
            "{i:>5} {:>6} {row}  {note}{}",
            l.kernel,
            args.join(", ")
        )
        .ok();
    }
    // Dasselbe als Ganzes: Unterschied zur Summe sind Wechsel zwischen Kerneln und kalte Caches.
    let whole = |n: usize| {
        let mut s = Vec::new();
        for _ in 0..ROUNDS {
            let run: Vec<Call<Metal>> = (0..n).flat_map(|_| calls[p.prepared..].to_vec()).collect();
            let t = device.run(&run).map_err(|e| e.to_string())?;
            s.push(t.as_secs_f64() / n as f64 * 1e6);
        }
        s.sort_by(f64::total_cmp);
        Ok::<_, String>(s[s.len() / 2])
    };
    let (one, many) = (whole(1)?, whole(8)?);
    writeln!(
        out,
        "Am Stueck    {one:>12.2} einzeln, {many:.2} achtmal hintereinander"
    )
    .ok();
    let [median, min, guess] = total;
    writeln!(out, "Je Lauf      {median:>12.2} {min:>11.2} {guess:>14.2}").ok();
    Ok(out)
}
