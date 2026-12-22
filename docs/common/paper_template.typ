// Academic preprint template for ATOME Project (arXiv / HAL / PDF/A-2b).
// Single-column research article layout with authentic horizontal logo
// (engraved atom + ATOME PROJECT / Nuclear Simulation), ISO date,
// name & email only, sharp corners, and clean non-colliding headers.

#let sans-font = "Atkinson Hyperlegible Next"
#let serif-font = "STIX Two Text"
#let math-font = "STIX Two Math"
#let mono-font = "JuliaMono"

#let ink = luma(20)
#let muted = luma(95)
#let hairline = luma(175)
#let tint = luma(248)

// Inline crimson marker for draft placeholders so none accidentally survive into the frozen PDF.
#let todo(body) = text(weight: "bold", fill: rgb("#b91c1c"))[#body]

// Horizontal ATOME Project logo: authentic engraved atom mark + ATOME PROJECT from logo_atome.svg.
// Keeps the masthead row at its compact 22pt height while letting the enlarged atom emblem breathe slightly.
#let atome-horizontal-logo(height: 22pt) = {
  box(height: height, width: 156pt, place(left + horizon, dy: -0.6pt, image("../assets/logo_atome_horizontal.svg", height: height * 1.24, alt: "ATOME Project")))
}

// Academic booktabs table helper: clean horizontal top, header, and bottom rules.
#let academic-table(columns: auto, align: auto, header: (), ..rows) = {
  table(
    columns: columns,
    align: align,
    stroke: none,
    inset: (x: 4.5pt, y: 4.2pt),
    fill: none,
    table.hline(stroke: 0.95pt + ink),
    table.header(
      ..header.map(h => text(font: sans-font, size: 8.1pt, weight: "bold", fill: ink, h)),
    ),
    table.hline(stroke: 0.5pt + ink),
    ..rows,
    table.hline(stroke: 0.95pt + ink),
  )
}

#let paper-doc(
  title: [],
  short-title: "Formally Verified GPU-Native Multiphysics Solver",
  authors: ((name: "Ugo Gosso", email: "contact@buzzybis.com"),),
  date: auto,
  abstract: [],
  keywords: (),
  body,
) = {
  let doc-date = if date == auto { datetime.today().display("[year]-[month]-[day]") } else { date }
  let author-names = authors.map(a => a.name)

  set document(
    title: title,
    author: author-names,
    date: if date == auto { datetime.today() } else { auto },
  )

  set text(font: serif-font, size: 10.0pt, fill: ink, lang: "en")
  show math.equation: set text(font: math-font)
  show math.equation.where(block: false): set math.frac(style: "horizontal")
  show math.equation.where(block: false): set math.lr(size: 1em)
  show math.equation.where(block: true): set block(above: 0.95em, below: 0.95em)
  show sym.lt.eq: sym.lt.eq.slant
  show sym.gt.eq: sym.gt.eq.slant
  show raw: set text(font: mono-font, size: 7.4pt)
  show link: set text(fill: rgb("#1a3e6e"))

  set page(
    paper: "a4",
    margin: (x: 2.1cm, top: 2.15cm, bottom: 2.1cm),
    header-ascent: 28%,
    footer-descent: 28%,
    header: context {
      if counter(page).get().first() > 1 {
        set text(font: sans-font, size: 7.8pt, fill: muted)
        block(
          width: 100%,
          inset: (bottom: 4pt),
          stroke: (bottom: 0.45pt + hairline),
        )[
          #grid(
            columns: (1fr, auto),
            align: (left + bottom, right + bottom),
            [#short-title], [ATOME Project],
          )
        ]
      }
    },
    footer: context {
      let cur = counter(page).get().first()
      let end-locs = query(<paper-body-end>)
      let body-total = if end-locs.len() > 0 {
        counter(page).at(end-locs.first().location()).first()
      } else {
        counter(page).final().first()
      }
      if cur <= body-total {
        set text(font: sans-font, size: 6.4pt, fill: muted)
        align(center, [#cur --- #body-total])
      }
    },
  )

  set par(justify: true, leading: 0.60em, spacing: 0.80em)
  set list(indent: 0.8em, body-indent: 0.45em, spacing: 0.48em)
  set enum(indent: 0.8em, body-indent: 0.45em, spacing: 0.48em)

  set heading(numbering: "1.1")
  show heading.where(level: 1): it => {
    block(sticky: true, above: 1.35em, below: 0.55em)[
      #set par(justify: false)
      #set text(font: sans-font, size: 11.8pt, weight: "bold", fill: ink)
      #if it.numbering != none {
        [#counter(heading).display(it.numbering)#h(0.55em)#it.body]
      } else {
        it.body
      }
    ]
  }
  show heading.where(level: 2): it => {
    block(sticky: true, above: 1.0em, below: 0.4em)[
      #set par(justify: false)
      #set text(font: sans-font, size: 10.1pt, weight: "bold", fill: luma(35))
      #if it.numbering != none {
        [#counter(heading).display(it.numbering)#h(0.45em)#it.body]
      } else {
        it.body
      }
    ]
  }
  show heading.where(level: 3): it => {
    block(sticky: true, above: 0.75em, below: 0.25em)[
      #set par(justify: false)
      #set text(font: sans-font, size: 9.4pt, weight: "semibold", style: "italic", fill: luma(45))
      #it.body
    ]
  }

  set math.equation(numbering: "(1)", supplement: [Eq.])

  show table: it => {
    set text(size: 8.2pt)
    set par(justify: false, leading: 0.45em)
    it
  }

  set figure(placement: none, gap: 0.35em)
  show figure.caption: it => {
    set text(size: 8.5pt, fill: luma(45))
    set par(justify: true, leading: 0.48em)
    it
  }
  show figure.where(kind: table): set figure.caption(position: top)
  show figure: set block(above: 0.85em, below: 0.9em)

  // --- Page 1 Research Masthead (Compact top margin + Authentic Horizontal Logo + ISO Date) ---
  v(-0.95cm)
  grid(
    columns: (1fr, auto),
    align: (left + horizon, right + horizon),
    atome-horizontal-logo(height: 22pt),
    text(font: sans-font, size: 8.2pt, fill: muted)[#doc-date],
  )
  v(0.28em)
  line(length: 100%, stroke: 0.9pt + ink)
  v(0.65em)

  // Title (centered)
  align(center, par(justify: false, leading: 0.48em,
    text(font: sans-font, size: 15.2pt, weight: "bold", fill: ink)[#title]
  ))
  v(0.55em)

  // Authors in 1, 2, or 3 centered columns depending on count
  let n-authors = authors.len()
  let author-cols = calc.min(calc.max(n-authors, 1), 3)
  align(center, grid(
    columns: (1fr,) * author-cols,
    column-gutter: 12pt,
    row-gutter: 6pt,
    align: center,
    ..authors.map(a => {
      par(justify: false, leading: 0.42em)[
        #text(font: sans-font, size: 10.2pt, weight: "semibold", fill: ink)[#a.name]#if "orcid" in a and a.orcid != none [#h(0.12em)#super(baseline: -0.38em)[#link(a.orcid)[#box(image("../assets/orcid_icon.svg", height: 6.8pt, alt: "ORCID"))]]]
        #if "email" in a and a.email != none [
          \ #text(font: mono-font, size: 8.1pt, fill: muted)[#a.email]
        ]
      ]
    }),
  ))
  v(0.75em)

  // Centered academic Abstract block (no gray background)
  align(center, block(
    width: 90%,
    stroke: (top: 0.6pt + hairline, bottom: 0.6pt + hairline),
    inset: (x: 4pt, y: 7.5pt),
    fill: none,
  )[
    #align(center, text(font: sans-font, size: 8.6pt, weight: "bold", tracking: 0.06em, fill: ink)[ABSTRACT])
    #v(0.3em)
    #align(left)[
      #set text(size: 9.0pt)
      #set par(justify: true, leading: 0.52em, spacing: 0.45em)
      #abstract
      #v(0.4em)
      #set text(size: 8.2pt, fill: luma(65))
      #set par(justify: false)
      #if keywords.len() > 0 [
        *Keywords:* #keywords.join([; ]).
      ]
    ]
  ])
  v(0.65em)

  body
}
