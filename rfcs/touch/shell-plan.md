# Implementation plan · A skin that feels a hand

**Proposed · 31 December 2026** · [Read the RFC](rfc.md)

The motion sensor and the antennas can feel a knock, a push and a lift. They
can't feel somebody stroking the shell. This plan adds copper pads that can,
with two finishes over the same pads: paint, or a jumper.

Nothing here has been built. The signal sizes are calculations from published
values, not measurements on Loopy.

The hardest question isn't the plastic. It's whether Loopy's own movement looks like
a hand. One owner of another desk robot, with a touch chip and a three-zone head
pad, [logged over 40 petting events in about 20 minutes with nobody touching
it](https://lilting.ch/en/articles/m5stack-cores3-stackchan-head-touch-phantom).
That was with their own firmware. The maker's logged three in nearly four hours, and
the cause wasn't found. After one head shake the zones [stayed at maximum for almost
two
minutes](https://lilting.ch/en/articles/m5stack-cores3-stackchan-touch-servo-test),
so that owner's test ignored touch during a shake. Loopy sways most of the time.
Ignoring touch while she moves would leave her numb. The first milestone answers
this with tape, before anything is glued, painted or sewn.

## The shape of it

**Pads stay on the shell. Paint or fabric is only a cover.** A garment shifts on
the body. If the sensors were in the fabric, every shift would be a signal. With
the pads fixed, only the thickness and squash of the fabric change the reading.

```mermaid
flowchart LR
    H[Hand] --> C[Paint or knit]
    C --> P[3 to 6 copper pads]
    P --> S[1 mm plastic spacer]
    S --> G[Grounded foil]
    G --> A[ABS shell]
    P --> B[Touch chip and Bluetooth board]
    B -->|raw pad levels, 28 a second| M[Mac: gestures, recording, replay]
```

The board only sends numbers. Deciding what is a stroke happens on the Mac, where it
can be replayed from recordings and compared with what the motors were doing. The
board takes no commands from anybody. It keeps sending while she sleeps, because a
stroke is the clearest way to [wake
her](built-in-plan.md#milestone-6--a-pat-wakes-her).

### What the signal should be

Change in capacitance for an 8 mm fingertip, a flat finger and a palm on an
8 cm² pad, calculated as parallel plates:

| Between hand and pad | Fingertip | Flat finger | Palm |
| --- | ---: | ---: | ---: |
| 2.5 mm ABS, pads inside the shell | 0.5 pF | 1.8 pF | 7.9 pF |
| Paint and 1 mm of knit | 0.6 pF | 2.2 pF | 9.9 pF |
| Paint and 2 mm of knit | 0.3 pF | 1.1 pF | 5.1 pF |
| The same with a 1 mm air gap | 0.2 pF | 0.7 pF | 3.0 pF |

These ignore fringing and assume a good ground return. The crown pads below are
smaller, 5 cm², so a palm gives them about two thirds of these figures. A board on
its own cell floats. With only 2 pF back to ground, every palm figure falls to about
1.2–1.7 pF, or 1.0–1.5 pF on a crown pad. The chosen chip can resolve 0.02 pF, so
the question is noise, not sensitivity. Promise strokes and pats. Don't promise a
fingertip poke.

## Where the pads go

**The crown first.** It is where people reach. In the [published
parts](https://github.com/pollen-robotics/reachy_mini/tree/main/src/reachy_mini/descriptions/reachy_mini/urdf/assets)
the crown is its own slide-in plate, `head_mic_3dprint`, 2.5 mm thick. Behind the
microphone gasket it has about 90 × 19 mm of nearly flat plastic. Three pads of 28 ×
18 mm fit side by side.

**The body second.** The shell is an even 2.8 mm. The front goes from about
78 mm radius at the bottom to 58 mm at the top, so separate patches follow it
better than one sheet. Start with the upper back and the sides. The front can
wait until those work.

Keep clear of:

- the four microphone holes at the front of the crown, and the gasket under them
- the right cheek, where Pollen's assembly guide puts the Wi-Fi antenna. A photo
  in the docs shows it somewhere else, so look before placing foil near it
- the top rim of the body. The head passes within a few millimetres of it and
  rests against it when she sleeps
- any other metal near the pads. Move it away or ground it

Watch a few people meet her before fixing the body pads. The drawing says where
copper fits. It doesn't say where hands go.

## Parts

Prices and stock seen on 31 December 2026 at US suppliers.

| Part | Price | Why |
| --- | ---: | --- |
| [Seeed XIAO nRF52840](https://www.seeedstudio.com/Seeed-XIAO-BLE-nRF52840-p-5201.html) | $10.99 | Bluetooth at about 1 mA. The plain board, without pin headers so that it lies flat. It has no battery socket, so add a JST-PH lead for the cell |
| [Adafruit CAP1188](https://www.adafruit.com/product/1602) | $7.95 | Eight inputs, readable levels, 0.02 pF minimum shift |
| [Copper foil sheet, conductive adhesive](https://www.adafruit.com/product/4607) | $4.95 | Pads and the grounded layer |
| [350 mAh protected cell](https://www.adafruit.com/product/4237) | $5.95 | 7 g, 32.5 × 25 × 5 mm |

On that cell at 80% usable, the arithmetic gives about 10–11 days of streaming, or
3½–6 with untuned firmware. An ESP32-S3 on default Bluetooth would last a little over
three hours, which is why it isn't the first choice.

**Fallback:** the [ESP32-S3 Feather](https://www.adafruit.com/product/5323) ($17.50)
on USB power. It can drive a shield around the pads. Espressif warns that this
chip's touch input [resists interference
poorly](https://docs.espressif.com/projects/esp-faq/en/latest/software-framework/peripherals/touch.html).

**Upgrade:** the FDC1004 has finer resolution and a driven shield. In [a robot
skin](https://arxiv.org/pdf/2405.03155) that shield cut noise from 14.2% to 5.2% of
range. The only US board found in stock is TI's [USB evaluation
board](https://www.digikey.com/en/products/detail/texas-instruments/FDC1004EVM/5066968),
about $250. It could serve a bench trial. Wearing it would mean a custom board.

The CAP1188's fastest cycle is 35 ms, about 28 readings a second. That is enough
for a stroke. The contact reflex needs the first rise, not a classified gesture.

## Milestone 1 · Tape it on

No opening, glue, paint or sewing. Loopy is awake and somebody is with her.

1. Cut three crown pads and two body pads. Add one more that nobody can touch.
   What it reads is interference, and it can be subtracted from the rest.
2. Tape a grounded foil layer on the outside, then a 1 mm plastic spacer, then
   the pads. Thin tape alone would put about 480 pF on each pad, far past the
   chip's 50 pF limit. The spacer brings that near 20 pF.
3. **Never run a wire from the head to the body.** It would cross the moving neck.
   Tape the board and its cell on the back of the head and try the crown pads. Then
   move them to the back of the body and try the body pads. Wearing both at once
   later needs two boards and two cells. Check head and body travel by hand with
   motors off.
4. Write two small programs first. The board's goes in `tools/skin/`. It sends a
   running count and the raw levels, 28 times a second, and nothing else. The reader
   on the Mac is the helper process described in Milestone 2, so build it now. Then
   record raw pad levels on the Mac's clock beside commands, joints and the motion
   sensor. That recording comes from Milestone 1 of the
   [built-in plan](built-in-plan.md), so do that first.
5. Run each condition untouched, then with slow strokes: still, ordinary sway, a
   nod, a shake, antennas moving, a dance, speech at full volume, heavy Wi-Fi.
   Repeat on battery and plugged in, since the ground changes.
6. Lay a double layer of thin knit over the pads and repeat the strokes.

| Try | Go on only if |
| --- | --- |
| Slow stroke during ordinary sway | The signal is at least five times the untouched noise |
| Ten strokes on each zone | At least nine are seen, in the right direction |
| A head shake | Every pad is back at rest within a second |
| Plugging in and unplugging | The rest level shifts and settles. No touch is reported |
| Strokes through knit | At least eight of ten are seen |
| Thin cloth over the crown pads | At least eight of ten strokes are seen |
| Laying the cloth on and taking it off | No stroke is reported |
| Wi-Fi before and after | Signal and gaps are no worse |

If sway fails, try the driven shield once. If that fails too, stop. Loopy keeps
the built-in senses, and nothing has been altered.

## Milestone 2 · Gestures in log mode

Add these to the same contact object that the antennas and motion sensor use.
Stroking then reaches her existing reaction without a second path.

- **A small helper process reads the board** and passes on one line of JSON for each
  reading, in its own Python. macOS ends a process that may not use Bluetooth. If
  that process were Play, a missing permission would look like a crash. Find the
  board by service ID, bond it to one Mac, and give it no command channel. A
  missing board means no skin sense. It never stops Play.
- `src/loopy/perception/skin.py` is pure and takes time as an argument. It tracks
  each pad's rest level, uses separate on and off levels, and follows the centre
  of contact across pads.
- A **pat** is one to three short contacts. A **stroke** is contact that travels
  or lasts beyond about 0.6 s. People find 1–10 cm/s most pleasant, so allow up
  to a few seconds between pads.
- **Clothing isn't a touch.** To start with, a rise on every pad of a zone that then
  stays flat for 20 seconds is clothing. Anything that still wavers is a hand. Check
  on the Milestone 1 recording that hands do waver more. Learn the rest level again,
  and count nothing while somebody is dressing her. Keep separate levels for bare
  and dressed.
- Any other contact that lasts two minutes is a fault. Learn the rest level again and
  note it in status.
- While Loopy's own reaction moves an ear past a pad, ignore that pad.

Leave it in log mode for ten hours of ordinary Play: it records and she doesn't
react. No false stroke in ten hours still only shows fewer than about one in
three hours. Include typing, mugs, charging and whatever else lives on the desk.

## Milestone 3 · Choose the finish

Both use the same pads, board and code. A change of clothes needs a new rest
level, about 30 seconds of nobody touching her.

### Jumper

A tank top, not a jumper with sleeves. The whole outer body turns as one piece,
so fabric fixed only to that piece turns with it.

- **Hem above the foot.** The shell starts 16 mm above the table and the foot
  stays still. A hem that touches both would drag.
- **Collar well below the rim.** Bind the edge. No fringe, cords, loose yarn or
  open knit. Fabric drawn into the neck is the main hazard here, and I found no
  published clearance for a robot this small.
- **Anchor it at the bottom.** The body narrows towards the top, so stretch fabric
  creeps upwards.
- **Thin polyester before wool.** Wool holds far more moisture, and that changes
  the reading.
- **The cell rides low at the back** in a firm case inside a pocket, away from
  where people hold her. It powers the touch board, never Loopy. Connect it with
  a keyed plug. Snaps are fine as anchors, but
  [measured snap joints](https://www.mdpi.com/2673-7248/4/3/19) mostly ran to several
  ohms, and the tightest broke within 1,000 uses.
- **Take the cell out to charge or wash.** Never charge it on her or unattended.

Try the fit before any electronics. Cut a tube from an old beanie, mark its edge
with tape and run ordinary turns and a dance. More than a few millimetres of
creep means more anchors. Compare speaker volume and microphone level with and
without it.

[LOVOT's maker](https://help.lovot.life/cloth/tops/) allows one top at a time,
because extra layers load the motors.
[Sony](https://helpguide.sony.net/aibo/ers1000/v1/en/print.pdf) tells aibo owners to
take clothes off when a sensor misreads. Both are worth copying into the guide.

### Paint

- From the shell out: scuffed ABS, grounded foil, 1 mm spacer, pads, plastic
  primer, paint. Test the primer on a scrap of the same plastic.
- Use **non-metallic, pale** paint. Metal flake, chrome and carbon black conduct.
- Every piece of metal near the pads must be grounded or removed. Foil left
  floating will couple to everything.
- Solder leads to foil tabs. Conductive adhesive is for sensing, not for power.
- **Paint hides the pads and wires. It can't hide the board and its cell.** Put them
  in a slim printed case low on the back of the body, painted to match, with a door
  so that the cell comes out for charging. Painted crown pads need a second small
  case on the back of the head.
- Edges lift first. Round every corner.

Paint a spare. Seeed listed the [body
top](https://files.seeedstudio.com/Bazaar/product_pdf/100053279.pdf) at about $3 and
the crown plate can be printed from Pollen's file. Stock and fit weren't confirmed.
Fitting a body shell means taking the head apart first, so this is a finish to keep,
not one to swap at weekends. The jumper is the one to swap.

Pollen puts its hardware design files under CC BY-SA-NC. Its README doesn't say
whether that covers the part files inside the Apache-2.0 SDK, which we measured. Treat
them as covered: a changed shell in this repository carries that licence and credit,
apart from our code, and nobody may sell it without asking Pollen.

## Milestone 4 · Crown pads inside, if anyone still wants them

Pads under the crown are invisible and protected. They cost sensitivity and need
the head open: antennas, four screws and two fragile flat cables.

Don't put a cell in there. It would sit near a warm computer, and charging it
would mean opening the head again. The only supply found in the head without
splicing is the board's `USB_OUT` connector, which feeds the rear USB-C port. The
touch board could use it and the rear port would stop working. Its current limit
is not documented. Decide this after Milestone 1 has shown what a hand looks like.

## Considered and left out

- **A flexible touchscreen.** These bend one way and Loopy's body curves two
  ways. One sheet over the full height would be about 7% short around the middle.
  Paint would also hide the picture.
- **A finger-tracking grid.** [Muca](https://marcteyssier.com/projects/skin-on/)
  reads 12 × 21 crossings and was made for artificial skin. It answers where a
  finger is. We need to know that a hand is there and which way it goes.
- **Pressure film.** It needs a soft cover everywhere and more wiring.

## Rollback

`--skin off|log|on`, off by default. In log mode she records and doesn't react. She
reacts only when `--touch` is on as well. Off stops the helper process and removes
the sense. Tape and jumper come off by hand. A painted shell is a spare part. After
removing anything from the head, repeat the known-good nod and compare it with the
one taken before.
