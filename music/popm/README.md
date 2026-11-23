# Music

Played by the robot while it roams (`firmware/drive/songs.h`, made with
`python3 tools/midi2song.py music/*.mid music/gavotte-en-rondeau.mid@2 music/chorales/*.krn music/goldberg/*.mid`). All from the
[Mutopia Project](https://www.mutopiaproject.org):

| File | Piece | Typeset by | License |
|---|---|---|---|
| `menuet-g.mid` | Menuet in G, BWV Anh. 114 (Christian Petzold, long credited to Bach) | Allen Garvin | Public domain |
| `menuet-g-minor.mid` | Menuet in G minor, BWV Anh. 115 | Allen Garvin | Public domain |
| `musette-d.mid` | Musette in D, BWV Anh. 126 | Allen Garvin | Public domain |
| `prelude-c.mid` | Prelude in C, WTC I, BWV 846 | Tobias Erbsland | Public domain |
| `bourree-1010.mid` | Cello Suite 4, BWV 1010: Bourrée II | (Mutopia) | Public domain |
| `gavotte-en-rondeau.mid` | Violin Partita 3, BWV 1006: Gavotte en Rondeau | (Mutopia) | CC BY-SA 3.0 |

`chorales/*.krn`: four-part chorales from Craig Stuart Sapp's digital edition of the 371 chorales
(<https://github.com/craigsapp/bach-370-chorales>, Breitkopf & Härtel numbering), **CC BY-NC-SA 4.0: non-commercial
use only**, so they can't ship in anything sold. Ein feste Burg (20, BWV 302), Nun danket alle Gott (32, BWV 386),
O Haupt voll Blut und Wunden (89, BWV 244/62), Allein Gott in der Höh sei Ehr (125, BWV 104/6), Wachet auf (179,
BWV 140/7), Christ lag in Todesbanden (184, BWV 4/8), Jesu, meine Freude (263, BWV 227/1), Wie schön leuchtet der
Morgenstern (278, BWV 436). Read as Humdrum `**kern` by `tools/midi2song.py`, played at ♩ = 72 with the fermatas held.

The Gavotte en Rondeau is CC BY-SA 3.0 (attribution, share alike); the rest is public domain.

`goldberg/*.mid`: Goldberg Variations, BWV 988, from the Mutopia Project, CC BY-SA 3.0 (attribution, share alike): the
Aria and variations 1, 2, 5, 8, 14, 16 (Ouverture), 17, 18, 20, 23, 26, 29 and 30 (Quodlibet). Repeats aren't played.
