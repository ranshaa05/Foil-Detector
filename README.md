# Foil finder

Finds where on the foil sheet a Wizards-era holo Pokémon card (1999 to 2003) was cut from, with how sure it is. Give it a card's name, a scan, or a
phone photo; it finds the card in the photo and straightens it.

## Run it

```
pip install -r requirements.txt
python -m foil_finder
```

It opens http://localhost:3210. On a phone on the same network, open the second address it prints. It uses the graphics card where there is one.

```
python -m foil_finder base1-4 photo.jpg    # prints the result instead, for card ids or pictures
python -m foil_finder --no-browser         # starts it without opening the browser
```

Set `FOIL_FINDER_PORT` to use another port.

## Use it from another site or program

| What | How |
| --- | --- |
| Open a card in it | link to `/?card=base1-4&name=Charizard` |
| Check that it's running, and which sets it knows | `GET /about` → `{ "name": "foil-finder", "sets": ["base1", …] }` |
| Get a card's place as JSON | `GET /find?id=base1-4`, or `POST /find` with a picture as the body |
| Use it in Python | `from foil_finder import card_in, load_sheets, locate` |

It answers programs and its own page. Another website's scripts can't read from it.

## What's in it

- `foil_finder/locate.py`: compares a card's sparkles with the sheets. On some cards, such as the Entei promo, two pieces of the pattern are joined and it
  jumps there: then both sides are looked up, and the page shows where the joint is.
  The page looks in the picture, around it (reverse holos, such as the Entei and Pichu promos, have their foil there), and where the e-Card sets have their picture.
- `foil_finder/crop.py`: finds the card in a photo.
- `foil_finder/artwork.py`: finds the artwork on the card, so that the previews show nothing else.
- `foil_finder/__main__.py`, `page.html`: the page and the command line.
- `foil_finder/sheets/`: the two foils, Starlight and Cosmos, and how each repeats. They were put together from many cards' scans.

The page shows the card on a printed sheet: 673 by 997 mm, 110 cards. Where Base Set's cards were on it is read off an uncut Unlimited sheet that Heritage
auctioned (lot 50039-50456): each was printed 7 or 8 times. The foil lay differently on every sheet, so it can't tell which of those a card was, and
other sets' sheets haven't been found.

Card scans and names come from [TCGdex](https://tcgdex.dev). Pokémon and the card artwork belong to their owners.
