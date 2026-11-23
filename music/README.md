# Music

Played by the duck's voice (Sing tab, `firmware/duck/songs.h`), made with:

    python3 tools/midi2song.py music/*.mid music/popm/*.mid music/popm/gavotte-en-rondeau.mid@2 \
        music/popm/chorales/*.krn music/popm/goldberg/*.mid

`tools/midi2song.py` is theobot-65x67's (only its output path changed). It moves each piece so its middle sits near C5.

`popm/`: popm's songs, copied from theobot-65x67 (`music/`); sources and licenses in `popm/README.md`. Its chorales are
**CC BY-NC-SA 4.0: non-commercial only**.

Added for the duck (2026-11-22), all from the [Mutopia Project](https://www.mutopiaproject.org):

| File | Piece | License |
|---|---|---|
| `flute-partita-allemande.mid` | Partita in A minor for solo flute, BWV 1013: Allemande (`bwv1013.mid`) | Public domain |
| `flute-partita-corrente.mid` | Partita in A minor for solo flute, BWV 1013: Corrente (`bwv1013-1.mid`) | Public domain |
| `flute-partita-sarabande.mid` | Partita in A minor for solo flute, BWV 1013: Sarabande (`bwv1013-2.mid`) | Public domain |
| `flute-partita-bourree-anglaise.mid` | Partita in A minor for solo flute, BWV 1013: Bourrée anglaise (`bwv1013-3.mid`) | Public domain |
| `air-g-string.mid` | Air ("on the G string"), Orchestral Suite 3, BWV 1068 | Public domain |
| `sheep-may-safely-graze.mid` | Schafe können sicher weiden, from BWV 208 | Public domain |
| `toccata-fugue-d-minor.mid` | Toccata and Fugue in D minor, BWV 565 | Public domain |
| `partita3-menuet1.mid` | Violin Partita 3, BWV 1006: Menuet I | CC BY-SA 3.0 |
| `partita3-bourree.mid` | Violin Partita 3, BWV 1006: Bourrée | CC BY-SA 3.0 |
| `partita2-giga.mid` | Violin Partita 2, BWV 1004: Giga | CC BY-SA 3.0 |
| `invention-01.mid` … `invention-13.mid` | Two-part Inventions 1, 4, 8, 13, BWV 772 / 775 / 779 / 784 | CC BY-SA 3.0 |

Not on Mutopia when looked for: the Badinerie (BWV 1067) and Jesu, Joy of Man's Desiring (BWV 147).
