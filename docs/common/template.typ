// Main-document template for Atome technical specifications.
// Uses Typst 0.15.1 + cached @preview/lovelace:0.3.1 for algorithms.

#import "@preview/lovelace:0.3.1": *

#let title-font = "Atkinson Hyperlegible Next"
#let note-bar = 2pt
#let rule = line(length: 100%, stroke: 1pt + luma(17))

#let base-style(doc) = {
  set text(font: "STIX Two Text", size: 10pt, lang: "en")
  show math.equation: set text(font: "STIX Two Math")
  // Inline math stays on the text line: fractions are set horizontally (a/b, with parentheses
  // added only where needed) and delimiters keep the text height, so an inline formula never
  // pushes its line away from its neighbours. Display equations keep stacked fractions.
  show math.equation.where(block: false): set math.frac(style: "horizontal")
  show math.equation.where(block: false): set math.lr(size: 1em)
  show sym.lt.eq: sym.lt.eq.slant
  show sym.gt.eq: sym.gt.eq.slant
  show raw: set text(font: "JuliaMono", size: 7.2pt)
  show heading: set text(font: title-font)
  show heading.where(level: 1): set block(above: 1.8em, below: 0.9em)
  show heading.where(level: 2): set block(above: 1.05em, below: 0.45em)
  doc
}

#let code-style(doc) = {
  show raw.where(block: true): it => {
    show raw.line: ln => {
      let digits = str(ln.count).len()
      box(width: digits * 0.62em, align(right, text(fill: luma(140), str(ln.number))))
      h(1em)
      ln.body
    }
    align(center, block(
      breakable: true,
      stroke: (y: 0.6pt + luma(150)),
      inset: (y: 8pt),
      align(left, it),
    ))
  }
  doc
}

#let note-box(title, bar-color, fill-color, body) = block(
  width: 100%,
  breakable: true,
  stroke: (left: note-bar + bar-color),
  inset: (left: 12pt, right: 10pt, y: 8pt),
  fill: fill-color,
  radius: (right: 4pt),
  above: 8pt,
  below: 8pt,
  [#text(font: title-font, weight: "bold")[#title] #linebreak() #body],
)

#let definition(title, body) = note-box([Definition --- #title], luma(85), luma(246), body)
#let assumption(title, body) = note-box([Scope & Assumption --- #title], luma(110), luma(248), body)
#let validity-box(title, body) = note-box([Validity Domain & Uncertainty --- #title], luma(70), luma(244), body)
#let theorem-box(title, body) = note-box([Mathematical Property --- #title], luma(55), luma(245), body)
#let contract-box(title, body) = note-box([Interface Contract --- #title], luma(95), luma(247), body)
#let guide-box(title, body) = note-box(title, luma(75), luma(247), body)

// Format a numeric value (float, int, or numeric string) in exact scientific notation
// as inline Typst math `$m times 10^(e)$` with `sig` coherent significant figures.
// Handles zero (and -0.0), negatives, exact trailing zeros, and rounding rollover.
#let sci(val, sig: 4, plus: false) = {
  let x = float(val)
  let sign-prefix = if x < 0.0 {
    "-"
  } else if plus and x > 0.0 {
    "+"
  } else {
    ""
  }
  if x == 0.0 {
    let mant-str = if sig <= 1 {
      "0"
    } else {
      "0." + "0" * (sig - 1)
    }
    math.equation(eval(mant-str + " times 10^(0)", mode: "math"))
  } else {
    let ax = calc.abs(x)
    let exp = int(calc.floor(calc.log(ax, base: 10)))
    let mant-f = ax / calc.pow(10.0, exp)
    if mant-f >= 10.0 {
      mant-f = mant-f / 10.0
      exp = exp + 1
    } else if mant-f < 1.0 {
      mant-f = mant-f * 10.0
      exp = exp - 1
    }
    let factor = calc.pow(10, sig - 1)
    let rounded = int(calc.round(mant-f * factor))
    if rounded >= factor * 10 {
      rounded = calc.quo(rounded, 10)
      exp = exp + 1
    } else if rounded < factor {
      rounded = factor
    }
    let s = str(rounded)
    let mant-str = if sig <= 1 {
      s
    } else {
      s.slice(0, 1) + "." + s.slice(1)
    }
    let expr = sign-prefix + mant-str + " times 10^(" + str(exp) + ")"
    math.equation(eval(expr, mode: "math"))
  }
}

#let proof(title: [Proof], body) = block(
  width: 100%,
  breakable: true,
  stroke: (left: 1pt + luma(160)),
  inset: (left: 10pt, right: 8pt, y: 5pt),
  above: 4pt,
  below: 8pt,
)[
  #set math.equation(numbering: none)
  #emph[#title.] #body #h(1fr) $square.stroked$
]

#let algorithm-box(title, body) = {
  figure(
    kind: "algorithm",
    supplement: [Algorithm],
    outlined: true,
  )[
    #set align(left)
    #set text(font: "JuliaMono", size: 8pt)
    #show raw: set text(size: 8pt)
    #show math.equation: set text(font: "STIX Two Math", size: 9.2pt)
    #set par(justify: false, leading: 0.9em)
    #pseudocode-list(
      booktabs: true,
      booktabs-stroke: 1pt + luma(17),
      stroke: 0.7pt + luma(160),
      hooks: 0.45em,
      indentation: 1.2em,
      line-gap: 0.9em,
      title-inset: 0.7em,
      numbered-title: title,
      body,
    )
  ]
}

#let spec-doc(
  title: [],
  subtitle: [],
  doc-id: "ATOME-SPEC",
  short-title: "Atome Specification",
  version: "v1.0",
  metadata-line: none,
  authors: ("BuzzY_",),
  date: auto,
  abstract: [],
  nomenclature: none,
  compact-layout: false,
  list-of-figures: false,
  chapter-pagebreaks: true,
  compact-frontmatter: false,
  chapter-banners: false,
  body,
) = {
  let doc-date = if date == auto { datetime.today().display("[year]-[month]-[day]") } else { date }
  set document(title: title, author: authors, date: if date == auto { datetime.today() } else { auto })
  show: base-style
  show: code-style
  let body-margin = if compact-layout {
    (x: 1.3cm, top: 1.8cm, bottom: 1.3cm)
  } else {
    (x: 2.5cm, y: 2.5cm)
  }
  set page(
    paper: "a4",
    margin: body-margin,
    header-ascent: if compact-layout { 0.35cm } else { 30% + 0pt },
    footer-descent: if compact-layout { 0.30cm } else { 30% + 0pt },
    header: context {
      if counter(page).get().first() > 1 {
        set text(size: 8pt, fill: luma(110))
        grid(
          columns: (1fr, auto),
          [#doc-id --- #short-title], [#version],
        )
        v(-4pt)
        line(length: 100%, stroke: 0.4pt + luma(180))
      }
    },
    footer: if compact-layout {
      context {
        if page.numbering != none {
          set text(size: 8pt, fill: luma(110))
          align(center, counter(page).display(page.numbering))
        }
      }
    } else {
      auto
    },
  )
  set par(justify: true)
  set heading(numbering: "1.1.1")
  show heading: it => {
    if it.numbering != none and not (chapter-banners and it.level == 1) {
      if chapter-banners and it.level == 2 {
        block(sticky: true, above: 1.05em, below: 0.42em)[
          #set par(justify: false)
          #set text(font: title-font, size: 10.6pt, weight: "bold", fill: luma(25))
          #text(fill: luma(90))[#counter(heading).display(it.numbering)]~--- #it.body
        ]
      } else {
        block(sticky: true)[
          #set par(justify: false)
          #counter(heading).display(it.numbering)~--- #it.body
        ]
      }
    } else {
      it
    }
  }
  set math.equation(supplement: [Eq.])

  show table: it => {
    set text(size: 8.8pt)
    set par(justify: false, leading: 0.48em)
    it
  }
  set table(
    stroke: 0.4pt + luma(180),
    inset: 5.5pt,
    fill: (x, y) => if y == 0 { luma(238) },
  )

  show figure.caption: set text(size: 8.8pt)
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.where(kind: "algorithm"): set figure.caption(position: top)
  show figure.where(kind: "algorithm"): set block(breakable: false)

  // Page 1: title page: title and subtitle, the project logo under them, authors and date.
  page(numbering: none, header: none, footer: none, margin: (x: 2.5cm, y: 2.5cm), {
    v(0.6fr)
    rule
    v(1.1em)
    align(center, text(weight: "bold", size: 24pt, font: title-font)[
      #title
    ])
    v(0.6em)
    align(center, text(size: 12.5pt, font: title-font, fill: luma(70))[
      #subtitle
    ])
    v(1.1em)
    rule
    v(1fr)
    // docs/assets/logo_atome.svg: its square canvas leaves an empty band under the
    // "Nuclear Simulation" line; the box trims only that band.
    let logo-w = 15cm
    align(center, box(width: logo-w, height: 0.93 * logo-w, clip: true, image(
      "../assets/logo_atome.svg",
      width: logo-w,
      alt: "Atome project logo",
    )))
    v(1fr)
    align(center, text(size: 11.5pt, font: title-font)[#authors.join(", ") · #doc-date])
    rule
  })

  // Page 2: copyright and licence (docs CC-BY-4.0, code MIT), contact, AI generation/review notice.
  let copyright-year = if date == auto { str(datetime.today().year()) } else { str(date).slice(0, 4) }
  let colophon-body = [
    *#doc-id (#version)* --- #short-title \
    Copyright © #copyright-year #authors.join(", ").

    This document is part of the *Atome* project and is available freely at #link("https://github.com/BuzzYbis/atome") under the *CC-BY-4.0 license* (documentation and non-code components), while project source code is licensed under the *MIT license*. \
    It is updated regularly with new information, corrections, and improvements; to find the latest version, please check the repository releases.

    If you have a comment, an observation, or find an error, please reach out via the project GitHub or send a mail to \[contact at buzzybis.com\]. \
    As this project is open to contributions, you are encouraged to propose fixes for observed issues or suggest additional content relevant to a chapter. Contributions are encouraged but shall be justified using logical or mathematical arguments or by referring to existing literature.

    This project uses AI tools to assist with parts of the generation, formatting, and review of its documentation and code. All physical models, equations, and verification checks remain under the author's direction and are validated against primary literature and automated tests.
  ]
  page(numbering: none, header: none, footer: none, margin: (x: 2.5cm, y: 2.5cm), {
    align(left + horizon, text(font: title-font, size: 10.5pt)[#colophon-body])
    align(right, line(length: 60%, stroke: 1pt + luma(17)))
  })

  // Page 3: abstract.
  page(numbering: none, header: none, footer: none, margin: (x: 2.5cm, y: 2.5cm), {
    v(0.5fr)
    rule
    v(1.2em)
    align(center, text(weight: "bold", size: 15pt, font: title-font)[Abstract])
    v(0.9em)
    align(center, block(width: 94%, align(left, text(size: 10.5pt)[#abstract])))
    v(1.2em)
    rule
    v(1fr)
  })

  // Roman-numeral front matter
  set page(numbering: "i")
  counter(page).update(1)
  [
    #show outline.entry: it => {
      let prefix = it.prefix()
      if prefix != none {
        link(
          it.element.location(),
          it.indented([#prefix~---], it.inner(), gap: 0.28em),
        )
      } else {
        it
      }
    }
    #if compact-frontmatter [
      #show heading: set block(above: 0.8em, below: 0.8em)
      #set par(leading: 0.85em)
      #set text(size: 10pt)
      #show outline.entry: it => {
        if it.level == 1 {
          block(above: 0.95em, below: 0.45em, strong(it))
        } else {
          block(above: 0.40em, below: 0.40em, it)
        }
      }
      #outline(title: [Contents], indent: auto, depth: 2)
    ] else [
      #outline(title: [Contents], indent: auto, depth: 2)
    ]
  ]

  if list-of-figures {
    if compact-frontmatter {
      v(1.4em)
      line(length: 100%, stroke: 0.5pt + luma(180))
      v(0.7em)
      [
        #show heading: set block(above: 0.6em, below: 0.8em)
        #set par(leading: 0.82em, spacing: 0.50em)
        #set text(size: 9pt)
        #show outline.entry: it => block(above: 0.58em, below: 0.58em, it)
        #outline(title: [List of Figures], target: figure.where(kind: image))
      ]
    } else {
      pagebreak(weak: true)
      outline(title: [List of Figures], target: figure.where(kind: image))
    }
  }

  if nomenclature != none {
    pagebreak(weak: true)
    [
      #set heading(numbering: none)
      #heading(level: 1, numbering: none, outlined: true)[Master Nomenclature & Unit Conventions]
      #nomenclature
    ]
  }

  // Arabic-numeral main body
  pagebreak(weak: true)
  set page(numbering: "1")
  counter(page).update(1)

  show heading.where(level: 1): it => {
    counter(math.equation).update(0)
    if chapter-pagebreaks {
      pagebreak(weak: true)
      block(above: if compact-layout { 0.8em } else { 1.8em }, below: if compact-layout { 0.65em } else { 0.9em }, it)
    } else if chapter-banners and it.numbering != none {
      let num = counter(heading).display(it.numbering)
      block(
        width: 100%,
        breakable: false,
        sticky: true,
        above: 1.45em,
        below: 0.65em,
        fill: luma(245),
        stroke: (top: 1.6pt + luma(35), bottom: 0.5pt + luma(180)),
        inset: (x: 9pt, y: 6.5pt),
      )[
        #set par(justify: false)
        #stack(
          spacing: 3.5pt,
          text(font: title-font, size: 7.5pt, weight: "bold", tracking: 0.08em, fill: luma(85))[CHAPTER #num],
          text(font: title-font, size: 12.2pt, weight: "bold", fill: luma(15))[#it.body],
        )
      ]
    } else {
      block(above: 1.4em, below: 0.6em, it)
    }
  }

  set math.equation(numbering: it => {
    let h = counter(heading).get()
    let sec = if h.len() > 0 { h.at(0) } else { 0 }
    numbering("(1.1)", sec, it)
  })

  body
}
