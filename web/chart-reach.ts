/** Compare shares of *reported chart streams* on the selected chart's date. */
export interface DatedChart {
    readonly market: string
    readonly origin: string
    readonly rows: readonly { readonly id: string; readonly streams: number }[]
}

export interface Share {
    readonly market: string
    readonly share: number
    readonly multiple: number | null
}

export interface Comparison {
    readonly globalShare: number | null
    readonly countries: readonly Share[]
    readonly otherDates: number
}

interface Appearance {
    market: string
    date: string
    share: number
}

/** Build once per release, including refreshes where only another market has changed. */
export class ChartIndex {
    private readonly tracks = new Map<string, Appearance[]>()

    constructor(charts: Readonly<Record<string, DatedChart>>) {
        for (const [key, chart] of Object.entries(charts)) {
            if (key !== chart.market) continue
            const valid = chart.rows.every(r => Number.isSafeInteger(r.streams) && r.streams > 0)
            if (!valid || new Set(chart.rows.map(r => r.id)).size !== chart.rows.length) continue
            const total = chart.rows.reduce((sum, row) => sum + row.streams, 0)
            if (!Number.isSafeInteger(total) || total === 0) continue
            for (const row of chart.rows) {
                const entries = this.tracks.get(row.id) ?? []
                entries.push({market: key, date: chart.origin, share: row.streams / total})
                this.tracks.set(row.id, entries)
            }
        }
    }

    compare(id: string, date: string): Comparison {
        const appearances = this.tracks.get(id) ?? []
        const current = appearances.filter(entry => entry.date === date)
        const globalShare = current.find(entry => entry.market === 'global')?.share ?? null
        const countries = current
            .filter(entry => entry.market !== 'global')
            .map(({market, share}) => ({
                market, share, multiple: globalShare === null ? null : share / globalShare
            }))
            .sort((a, b) => b.share - a.share || a.market.localeCompare(b.market))
        return {globalShare, countries, otherDates: appearances.length - current.length}
    }

    csv(id: string, date: string, market: string): (number | string | null)[] {
        const c = this.compare(id, date)
        const local = c.countries.find(entry => entry.market === market)
        const share = market === 'global' ? c.globalShare : local?.share
        return [
            share == null ? null : 100 * share,
            c.globalShare == null ? null : 100 * c.globalShare,
            local?.multiple ?? null, c.countries[0]?.market ?? null, c.countries.length
        ]
    }
}

export const columns = ['chart_share_pct', 'global_chart_share_pct', 'share_vs_global',
    'highest_share_country', 'same_day_countries']

function percentage(share: number): string {
    return share < 0.0001 ? '<0.01%' : (share * 100).toFixed(2) + '%'
}

function ratio(multiple: number): string {
    return multiple < 0.01 ? '<0.01×' : multiple.toFixed(2) + '×'
}

function node<K extends keyof HTMLElementTagNameMap>(tag: K, text = ''): HTMLElementTagNameMap[K] {
    const item = document.createElement(tag)
    item.textContent = text
    return item
}

/** This panel is descriptive only and never writes back to input rows or predictions. */
export function render(container: HTMLElement, result: Comparison, labels: Readonly<Record<string, string>>,
                       date: string, id: string, current: string): void {
    container.replaceChildren()
    const first = result.countries[0]
    container.hidden = !first
    if (!first) return

    const heading = node('h4', 'Share of daily chart streams')
    const intro = node('p')
    const leader = labels[first.market] ?? first.market
    const start = result.countries.length > 1 ? 'Highest share on ' : 'Country share on '
    intro.append(start + date + ' · ', node('strong', leader + ' ' + percentage(first.share)))
    if (result.globalShare !== null) {
        intro.append(' · Global ' + percentage(result.globalShare))
    }
    container.append(heading, intro)
    const list = node('ol')
    for (const item of result.countries) {
        const row = node('li')
        const name = node('a', labels[item.market] ?? item.market)
        name.href = '?' + new URLSearchParams({market: item.market, track: id})
        if (item.market === current) name.setAttribute('aria-current', 'page')
        const bar = node('span')
        bar.className = 'shareRail'
        bar.setAttribute('aria-hidden', 'true')
        const fill = node('i')
        fill.style.width = (100 * item.share / first.share) + '%'
        bar.append(fill)
        row.append(name, bar, node('b', percentage(item.share)))
        if (item.multiple !== null) row.append(node('span', ratio(item.multiple)))
        list.append(row)
    }
    container.append(list)
    const guide = result.globalShare === null
        ? 'No Global comparison is available for this song on that date.'
        : '2× means twice the song’s share on the Global chart.'
    const excluded = result.otherDates
        ? ' Other reporting dates appear only in the table below.' : ''
    container.append(node('p', 'Each share divides the song’s daily streams by all reported streams on that chart. '
        + guide + excluded))
}

export interface ForecastCheck {
    readonly date: string
    readonly timing?: string
    readonly model: string
    readonly n: number
    readonly exits: number
    readonly mae?: number
    readonly baseline?: number
    readonly coverage?: number
    readonly brier: number
    readonly calibration?: readonly (readonly [number, number, number])[]
}

/** Stream errors use returners. Retention uses all issued song-days. */
export function summarize(checks: readonly ForecastCheck[], timing = 'all', model = 'all') {
    const days = checks.filter(c => (timing === 'all' || c.timing === timing) &&
        (model === 'all' || c.model === model))
    let streams = 0, issued = 0, error = 0, naive = 0, covered = 0, brier = 0
    const bins = Array.from({length: 5}, () => ({n: 0, stayed: 0, expected: 0}))
    for (const c of days) {
        const count = c.n + c.exits
        issued += count
        brier += c.brier * count
        if (c.n && c.mae != null && c.baseline != null && c.coverage != null) {
            streams += c.n
            error += c.mae * c.n
            naive += c.baseline * c.n
            covered += c.coverage * c.n
        }
        c.calibration?.forEach(([n, stayed, expected], i) => {
            const bin = bins[i]
            if (bin) {
                bin.n += n
                bin.stayed += stayed
                bin.expected += expected
            }
        })
    }
    return {days, streams, issued, bins, brier: issued ? brier / issued : null,
        mae: streams ? error / streams : null, baseline: streams ? naive / streams : null,
        coverage: streams ? covered / streams : null, saving: naive ? 1 - error / naive : null}
}

/** Map one horizon onto the ranking and comparison view without editing the feed. */
interface DayRow {
    prediction: number
    low: number
    high: number
    retention: number
    week_prediction?: number
    week_low?: number
    week_high?: number
    week_presence?: number
}

export function horizon<T extends DayRow>(rows: readonly T[], days: 1 | 7) {
    if (days === 1) return rows
    if (days !== 7) throw new RangeError('Unsupported forecast horizon')
    return rows.map(r => {
        const {week_prediction: point, week_low: low, week_high: high, week_presence: p} = r
        if (point == null || low == null || high == null || p == null ||
            ![point,low,high,p].every(Number.isFinite) || low < 0 || point < low ||
            point > high || p < 0 || p > 1) throw new RangeError('Missing day-seven forecast')
        return {...r, prediction: point, low, high, retention: p}
    })
}
