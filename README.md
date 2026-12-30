# Foil finder

Finds where on the foil sheet a holo Pokémon card from Base Set to Arceus (1999 to 2009) was cut from, with how sure it is. Give it a card's name, a scan, or a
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
  The page looks in the picture, around it (reverse holos, such as the Entei and Pichu promos, have their foil there), and where the e-Card and later sets have their picture.
- `foil_finder/crop.py`: finds the card in a photo, and turns it the right way up (`way_up.png`: what each era's cards look like that way up).
- `foil_finder/artwork.py`: finds the artwork on the card, so that the previews show nothing else.
- `foil_finder/stamp.py`: looks for the holo pattern of the stamp on Legend Maker's reverse holos, besides the foils. They have the same Cosmos foil as
  ordinary holos, so only that tells them apart. Its sheet, `sheets/fr/legend-maker.png`, is made of the sparkles of 14 French cards. It only names the set: which foil a card has, and
  where on it, is told by the foils alone, and the stamp is left out of that.
- `foil_finder/__main__.py`, `page.html`: the page and the command line.
- `foil_finder/sheets/`: the foils, and how each repeats. They were put together from many cards' scans: Starlight and Cosmos from holos, and those of two sets'
  reverse holos, Hidden Legends (rows of energy symbols) and Deoxys (small tiles), from French ones with the drawing taken out.

Most holos up to Supreme Victors have Starlight or Cosmos. These have another foil, so nothing is found on them: Neo Destiny's Shining cards, most of Delta Species,
Holon Phantoms and Dragon Frontiers (smooth foil, without shapes), a few Cracked Ice cards, and Arceus with the late Diamond & Pearl promos. Those last ones have "Pixel
Cosmos": it repeats after 20 cm or more, too far to put its sheet together from the scans there are. The same goes
for FireRed & LeafGreen's reverse holos (scattered energy symbols), Emerald's and Unseen Forces' (Poké Balls). Other EX reverse holos are smooth,
or there's no clear scan of them to go by.

## What it can't tell

- **A reverse holo by its name or id:** that looks up the scan of the ordinary card, which can have another foil. Give it a picture of the reverse holo instead.
- **An English Legend Maker reverse from an ordinary holo:** the stamp's pattern is the set's name, so it's another one in each language, and only the French one is
  known. No scan shows the others: those cards are found as Cosmos. A few clear pictures of them would do to make `sheets/en/legend-maker.png`.
- **Which repeat a card is from:** a place is always one within the foil's repeat. Deoxys' is only 4.1 by 4.4 mm, so about 90 fit in a card's picture: there it
  says how the pattern lines up with the card, not where on the foil the card was. Hidden Legends' rows are the same again every 12.7 mm down.
- **Small pictures:** the fine lines of Deoxys' foil blur away. One of 325 by 450 pixels was found with its place, one of 172 by 240 only just, and another that
  size not at all.
- **A card that's small and slanted in a photo:** it can be cut out with some of the table around it, and then its foil may not be found. Fill the photo with the card.

The page shows the card on a printed sheet: 673 by 997 mm, 110 cards. Where Base Set's cards were on it is read off an uncut Unlimited sheet that Heritage
auctioned (lot 50039-50456): each was printed 7 or 8 times. The foil lay differently on every sheet, so it can't tell which of those a card was, and
other sets' sheets haven't been found.

Card scans and names come from [TCGdex](https://tcgdex.dev). Pokémon and the card artwork belong to their owners.
