# Instrucciones para Claude en este repositorio

## Escritura: evitar las marcas de texto generado por IA

Rige para todo texto que lea una persona: el manuscrito y el suplemento (`paper/*.tex`),
leyendas de figuras y tablas, `docs/`, README, respuestas a revisores y mensajes de commit.
La referencia es <https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing> (revisada el
2026-11-19). Antes de entregar un párrafo, releerlo contra esta lista y reescribir lo que
calce. Las reglas valen igual en inglés y en español.

### Contenido

- **No inflar la importancia.** Fuera: *plays a crucial/pivotal/key/vital role*, *is a
  testament to*, *underscores/highlights the importance of*, *reflects broader*, *marks a
  shift*, *sets the stage for*, *evolving landscape*, *deeply rooted*. Decir qué se midió
  y cuánto dio.
- **No cerrar frases con un gerundio que interpreta.** Fuera las colas *, highlighting…*,
  *, underscoring…*, *, emphasizing…*, *, reflecting…*, *, ensuring…*, *, contributing
  to…*, *, fostering…*. Si la consecuencia importa, va en una frase propia con sujeto y
  verbo.
- **No atribuir a nadie.** Fuera *studies have shown*, *experts argue*, *it is widely
  recognized*, *several studies* cuando se citan uno o dos. Cada afirmación sobre la
  literatura lleva su cita, y el número de estudios que se dice es el que se cita.
- **No insinuar una relación sin nombrarla.** *Associated with*, *linked to*, *in
  connection with* solo cuando describen una asociación estadística medida; si no, decir
  cuál es la relación.
- **Sin el párrafo molde de desafíos y perspectivas.** Fuera *Despite these challenges…*,
  *Future work should…* como cierre genérico. Las limitaciones se escriben con su causa y
  su efecto sobre un resultado concreto.

### Lenguaje

- **Vocabulario marcado, no usar:** *delve*, *crucial*, *pivotal*, *tapestry*, *testament*,
  *underscore*, *showcase*, *intricate*, *interplay*, *landscape* (abstracto), *vibrant*,
  *foster*, *enduring*, *garner*, *meticulous*, *boasts*, *bolster*, *leverage*,
  *multifaceted*, *valuable insights*, *align with*, *enhance*, *Additionally* y
  *Moreover* como arranque de frase, *it is important to note that*, *notably*.
- **Términos con uso técnico legítimo:** *robust*, *significant*, *highlight*, *key* se
  permiten solo en su sentido técnico (estimador robusto, significancia estadística) y
  nunca como adorno.
- **Usar "is/are".** Fuera *serves as*, *stands as*, *functions as*, *represents* cuando
  basta *is*; fuera *features*, *offers*, *boasts* cuando basta *has*.
- **Sin paralelismos negativos.** Fuera *not only X but also Y*, *it is not X, it is Y*,
  *X rather than Y* como recurso retórico, *no X, no Y, just Z*. Afirmar Y. La negación se
  permite cuando el lector necesita saber qué se descartó (un control, una alternativa
  medida).
- **Sin encuadres correctivos de relleno.** Fuera *should be treated as… rather than…*,
  *does not establish that…* cuando nadie afirmó lo contrario.
- **Sin tríadas automáticas.** Una lista tiene tantos elementos como cosas hay; no
  completar a tres.
- **Sin variación elegante.** Un concepto lleva un solo nombre en todo el texto
  (*reflectance* no alterna con *spectral information* ni *the sensor*).
- **Sin rangos falsos.** *From X to Y* solo cuando X e Y son extremos de una misma escala.

### Forma

- **Sin raya (—) como pausa.** Usar coma, punto o paréntesis.
- **Sin negrita de énfasis en el manuscrito** ni listas con rótulo en negrita y dos
  puntos dentro del texto corrido.
- **Títulos en minúscula de oración**, no en mayúscula de título.
- **Sin emojis y con comillas rectas** en fuentes `.tex`, `.md` y código.

### Restos de conversación

- **Nada dirigido al usuario dentro de un archivo:** *Certainly*, *I hope this helps*,
  *Here is the revised paragraph*, *let me know*.
- **Sin marcadores sin rellenar** (`[citation]`, `XX`, `TODO` anónimo). Lo pendiente en el
  manuscrito se marca con `\falta{}`.
- **Sin disculpas de cobertura:** *based on available information*, *details are not
  widely documented*.

### Citas

- **Cada entrada nueva de `paper/refs.bib` se verifica** contra Crossref o el PDF: DOI que
  resuelve al artículo correcto, autores, año, volumen y páginas.
- **Una cifra tomada de un artículo se contrasta con el texto completo**, no con el
  resumen. Si solo se vio el resumen, decirlo al autor.

### Lo que no es señal

Gramática correcta, registro formal y conectores sueltos (*however*, *therefore*) no son
marcas por sí solos. No degradar la prosa para evitarlos: el problema son los patrones de
arriba, y sobre todo su acumulación.
