# Real-image check with photos from Wikimedia Commons

The team had no labeled photos of its own yet, so on 2026-12-05 we ran the final model on freely licensed real images of printed Uzbek text from Wikimedia Commons. The images were **not** used for training or model selection; E1 was chosen on synthetic val before this check. They have no labels, so the results below are judged by eye, line by line. This is not a CER number and not a replacement for `data/real/test.tsv`.

Pipeline: exactly the web app's (`app.server.open_photo` → `preprocess_page` → `segment_lines` → `Recognizer`), model `runs/E1_crnn_synth/best.pt`, greedy decoding, CPU. Images are Commons' 1920-px renders of the originals. Files in `out/` show the line boxes our segmentation found.

## Results

| Image | Kind | Lines found | Result |
|---|---|---|---|
| `cyr_article_page.jpg` | printed journal page (PDF render), Cyrillic + English | 35 | All 31 body lines read exactly, judged by eye, in a Times-style font that is not among our 26 training fonts |
| `lat_wikipedia_screenshot.jpg` | screenshot of uz.wikipedia, Latin, letters ~10 px tall | 26 | Paragraph lines read nearly word for word; the table at the bottom is unreadable |
| `cyr_newspaper_crop_poem.jpg` | phone photo of a 1990s newspaper, poem column cropped by hand | 12 | Lines that segmentation separated read with a few letter errors ("етар шукча жввру жафолар" for "етар шунча жавру жафолар"); one box merged four lines into garbage |
| `cyr_newspaper_crop_column.jpg` | same photo, one narrow text column cropped by hand | 16 | About half of the boxes hold two merged lines and come out as garbage; the single-line boxes are partly readable |
| `cyr_dictionary_title.jpg` | phone photo of a dictionary title page | 9 | Large headings correct ("РЕДАКЦИОН КОЛЛЕГИЯ:", "I TOM"); the small print fails |
| `cyr_dictionary_page.jpg` | phone photo of a two-column dictionary page | 24 | Each box spans both columns and often two lines; only fragments are readable ("звачениё — маънодр") |
| `cyr_book_cover.jpg` | phone photo of a book cover, tilted, decorative fonts | 11 | Fails; only the author line is close ("Жеймс Клирег" for "Жеймс Клир") |
| `cyr_newspaper.jpg`, `lat_plaque_scene.jpg`, `cyr_board_scene.jpg` | whole newspaper with dark borders; signs on walls | 1 or 2 | Segmentation returns the whole image as one "line" because the page does not fill the frame; the board also has light text on a dark background |

What it shows:
- The recognizer, trained only on synthetic lines, transfers to real printed text: clean line crops are read exactly or nearly so, in fonts it never saw.
- The weak link on phone photos is line segmentation, not recognition. Tight line spacing, slight curvature, several columns, and background around the page make `segment_lines` merge lines or the whole image, and a merged crop cannot be read.
- For the demo: photograph one column of a printed page so that it fills the frame, flat and evenly lit.

## After the segmentation fix (2026-12-07)

`segment_lines` now ignores frames and borders around the text and splits tightly spaced small print. Rerunning the same pipeline on these images gives the same boxes for five of them and finds more lines in the other five: `cyr_dictionary_page` 24 → 59, `cyr_newspaper_crop_column` 16 → 28, `cyr_dictionary_title` 9 → 15, `lat_plaque_scene` 1 → 4, `cyr_newspaper` 1 → 2. The table above and the images in `out/` are from the 2026-12-05 run, before the fix.

## Sources (all CC BY-SA, reused unchanged as test input only)

| File here | Commons file | Author | License |
|---|---|---|---|
| `cyr_article_page.jpg` | [НУТҚ МОҲИЯТИНИ ТАШКИЛ ЭТУВЧИ МУҲИМ ВОСИТА.pdf](https://commons.wikimedia.org/wiki/File:НУТҚ_МОҲИЯТИНИ_ТАШКИЛ_ЭТУВЧИ_МУҲИМ_ВОСИТА.pdf), page 1 | Aziza Aripova | CC BY-SA 4.0 |
| `lat_wikipedia_screenshot.jpg` | [Uzbek language in Uzbek Wikipedia.JPG](https://commons.wikimedia.org/wiki/File:Uzbek_language_in_Uzbek_Wikipedia.JPG) | Ash | CC BY-SA 3.0 |
| `cyr_newspaper.jpg` and its two crops | [Oʻzbekiston adabiyoti va sanʼati gazetasi.jpg](https://commons.wikimedia.org/wiki/File:Oʻzbekiston_adabiyoti_va_sanʼati_gazetasi.jpg) | Alpasli | CC BY-SA 4.0 |
| `cyr_dictionary_title.jpg` | [Первая страница 1-тома русско-узбекского словаря.jpg](https://commons.wikimedia.org/wiki/File:Первая_страница_1-тома_русско-узбекского_словаря.jpg) | Химик1991 | CC BY-SA 4.0 |
| `cyr_dictionary_page.jpg` | [Русско-узбекский словарь ( список помет ...)1.jpg](https://commons.wikimedia.org/wiki/File:Русско-узбекский_словарь_(_список_помет_...)1.jpg) | Химик1991 | CC BY-SA 4.0 |
| `cyr_book_cover.jpg` | [Atom odatlar 2.jpg](https://commons.wikimedia.org/wiki/File:Atom_odatlar_2.jpg) | Solijon Solayev | CC BY-SA 3.0 |
| `lat_plaque_scene.jpg` | [Information about Namazgah Mosque in Samarkand in Uzbek language.jpg](https://commons.wikimedia.org/wiki/File:Information_about_Namazgah_Mosque_in_Samarkand_in_Uzbek_language.jpg) | Akhemen | CC BY-SA 4.0 |
| `cyr_board_scene.jpg` | [Door an information in Uzbek language (in Uzbek cyrillic) at the entrance to the Abdu Berun Complex in Samarkand.jpg](https://commons.wikimedia.org/wiki/File:Door_an_information_in_Uzbek_language_(in_Uzbek_cyrillic)_at_the_entrance_to_the_Abdu_Berun_Complex_in_Samarkand.jpg) | Akhemen | CC BY-SA 4.0 |

The two `_crop_` files and everything in `out/` are our derivatives of the newspaper and page images above, under the same licenses.
