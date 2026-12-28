//! Check the public hourly replay from tools/season.py using the Rust API.
use probcast::jiff::{Timestamp, civil::date, tz::TimeZone};
use probcast::{Baseline, Board, Cutoff, Day, Forecaster, Levels, Metric, Series};
use std::io::{self, Read};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // At most one MiB of timestamp, load and price triples, with a fixed warm-up.
    let mut input = String::new();
    if io::stdin().take(1_048_577).read_to_string(&mut input)? > 1_048_576 {
        return Err("season input exceeds one MiB".into());
    }
    let (mut starts, mut load, mut price) = (Vec::new(), Vec::new(), Vec::new());
    for line in input.lines() {
        let mut fields = line.split_whitespace();
        if starts.len() >= 10_224 {
            return Err("too many hours".into());
        }
        starts.push(fields.next().ok_or("missing timestamp")?.parse::<Timestamp>()?);
        load.push(fields.next().ok_or("missing load")?.parse::<f64>()?);
        price.push(fields.next().ok_or("missing price")?.parse::<f64>()?);
        if fields.next().is_some() {
            return Err("extra field".into());
        }
    }
    if starts.len() != 10_224 || starts[0] != "2018-10-31T23:00Z".parse::<Timestamp>()? {
        return Err("expected November 2018 through December 2019 in Berlin".into());
    }
    let days = Day::range(date(2019, 1, 1), date(2019, 12, 31), &TimeZone::get("Europe/Berlin")?, 60)?;
    for (name, values, cutoff, panel) in [
        ("load", load, Cutoff::Metered(11, 30), Baseline::METERED.as_slice()),
        ("price", price, Cutoff::Prices(11, 30), Baseline::PRICES.as_slice()),
    ] {
        let history = Series::from_timestamps(&starts, 60, &values)?;
        let models: Vec<&dyn Forecaster> = panel.iter().map(|b| b as &dyn Forecaster).collect();
        let mut board = Board::new(cutoff).with_reference("naive-week");
        board.run(name, &models, history, &days, &Levels::deciles())?;
        for row in board.rank(Metric::Wis)?.rows {
            let audit = row.audit.first().ok_or("no audit")?;
            println!(
                "{name} {} {} {} {} {}",
                row.model,
                audit.paired_days,
                audit.paired_slots,
                row.failed,
                row.relative.ok_or("no WIS ratio")?.value
            );
        }
    }
    Ok(())
}
