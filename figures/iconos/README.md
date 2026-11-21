# Iconos vectoriales para el panel c de la figura 1

SVG planos, dos tonos, en la paleta de la figura. Pensados para el estilo de las figuras
conceptuales de Nature: silueta llena en gris pizarra con detalle en el color de su modulo.

`scripts/147_figura1_nature.py` los inserta solo si existe el PNG correspondiente en esta
carpeta, porque matplotlib no lee SVG. Para generarlos:

    for f in *.svg; do inkscape "$f" -o "${f%.svg}.png" -d 600 -b white -y 0; done

o con rsvg-convert:

    for f in *.svg; do rsvg-convert -d 600 -p 600 -b none "$f" -o "${f%.svg}.png"; done

Sin los PNG la figura sale igual, sin iconos. Los nombres que el script busca son los de los
archivos de esta carpeta: `satelite`, `clima`, `ubicacion`, `parcela`, `margen`.

Son de autoria propia, dibujados a mano en SVG, asi que no arrastran licencia de terceros.
