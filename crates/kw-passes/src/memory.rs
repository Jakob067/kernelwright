//! Speicherplan: alle Zwischenpuffer liegen in einem gemeinsamen Block.

use kw_ir::loops::{Buffer, Program, Slot};

/// Ausrichtung jedes Puffers in Byte; mehr als jeder Datentyp und jede Cachezeile braucht.
const ALIGN: u64 = 256;

struct Life {
    buffer: usize,
    bytes: u64,
    /// Erster und letzter Start, der den Puffer benutzt.
    from: usize,
    to: usize,
    /// Vorbelegte und vorbereitete Puffer behalten ihren Inhalt ueber alle Laeufe.
    kept: bool,
}

/// Vergibt die Offsets. Mit `reuse` teilen sich Puffer Speicher, deren Lebensdauern sich nicht
/// ueberschneiden: der groesste zuerst, jeder in die kleinste passende Luecke (Idee: greedy by size,
/// Pisarchyk und Lee, 2020). Sonst liegen alle nebeneinander.
///
/// Vorbedingung: Starts stehen in Ausfuehrungsreihenfolge. Aendert nur Offsets.
pub fn plan(p: &mut Program, reuse: bool) {
    let mut lives: Vec<Life> = Vec::new();
    for (buffer, b) in p.buffers.iter().enumerate() {
        if !matches!(b.slot, Slot::Temp { .. }) {
            continue;
        }
        let used = |(_, l): &(usize, &kw_ir::loops::Launch)| l.args.contains(&buffer);
        let mut uses = p.launches.iter().enumerate().filter(used).map(|(i, _)| i);
        let from = uses.next().unwrap_or(0);
        lives.push(Life {
            buffer,
            bytes: b.bytes().next_multiple_of(ALIGN),
            from,
            to: uses.next_back().unwrap_or(from),
            kept: b.fill.is_some(),
        });
    }
    for l in &mut lives {
        l.kept |= l.from < p.prepared && l.to >= p.prepared;
    }
    lives.sort_by_key(|l| std::cmp::Reverse(l.bytes));
    let mut placed: Vec<(u64, &Life)> = Vec::new();
    for l in &lives {
        let conflicts = |o: &Life| !reuse || l.kept || o.kept || l.from <= o.to && o.from <= l.to;
        let mut taken: Vec<(u64, u64)> = placed
            .iter()
            .filter(|(_, o)| conflicts(o))
            .map(|&(at, o)| (at, at + o.bytes))
            .collect();
        taken.sort_unstable();
        let (mut end, mut best) = (0, None);
        for (from, to) in taken {
            let gap = from.saturating_sub(end);
            if gap >= l.bytes && best.is_none_or(|(size, _)| gap < size) {
                best = Some((gap, end));
            }
            end = end.max(to);
        }
        let offset = best.map_or(end, |(_, at)| at);
        placed.push((offset, l));
        let b: &mut Buffer = &mut p.buffers[l.buffer];
        b.slot = Slot::Temp { offset };
    }
}
