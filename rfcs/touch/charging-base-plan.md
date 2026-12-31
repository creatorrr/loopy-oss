# Implementation plan · Put her down and she charges

**Proposed · 31 December 2026** · [Read the RFC](rfc.md)

Lift Loopy off a base, carry her about, set her back down, and she charges. No
plug, no opened robot, no cut shell.

It looks possible. **This plan asks for approval to measure, not to build.** A
first circuit was drafted for this RFC and then checked. It couldn't meet its own
limits. What it got wrong is below so that nobody has to find out again.

The hardest question is where charging is controlled. Everything published points
inside Loopy, and nothing says it outright.

## What is known

| | Known | Source |
| --- | --- | --- |
| Input range | 6.8–7.6 V | [Pollen's hardware page](https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/platforms/reachy_mini/hardware.md) |
| Adapter | A separate brick on the cable. The label on the one Seeed sells for her reads "AC/DC ADAPTER", 7.3 V, 5 A, centre pin positive, and "Power Supply" beside the UL mark. The plug is 5.5 × 2.5 mm. The Lite, which has no battery, gets the same rating | The photo in [Seeed's datasheet](https://files.seeedstudio.com/Bazaar/product_pdf/100007503.pdf) and [its parts list](https://www.seeedstudio.com/Reachy-Mini-Wireless-Kit-p-6724.html). Pollen's FAQ says "7V-5A" |
| Rating on the Wireless certificate | 7.3 V, 5 A | [FCC report](https://files.seeedstudio.com/Seeed_Certificate/documents_certificate/100090917-FCC.pdf) |
| Charger | "Wireless includes a proper battery charger." It doesn't say where | [Pollen's troubleshooting page](https://huggingface.co/docs/reachy_mini/en/troubleshooting) |
| Battery | Two LiFePO4 cells, 6.4 V, 2000 mAh, 12.8 Wh | Pollen's hardware page |
| Replacement pack | Charge at up to 7.3 V. At most 1 A from 15 to 45 °C, 0.6 A from 5 to 15 °C, 0.4 A from 0 to 5 °C. No charging outside 0–45 °C. Cut-off at 4.0 V | [A reseller's listing](https://www.pakronics.com.au/products/lithium-ion-battery-for-reachy-mini-wireless-kit-ss100052655) |
| Rear USB-C | An output. It doesn't charge her | Pollen's hardware page |
| Voltage while plugged in | 7.2–7.3 V at the motors, read with the motors off. She has also run while plugged in, without a labelled reading | [Our note of 30 November](../../research/measurements/body-gym-v53-physical-contact-2026-11-30.md) |

Not known: where charge control sits, the adapter's own current limit, what current
she draws while running and charging, whether the jack is live when unplugged, and
whether she stays up when power comes and goes.

The adapter looks like a plain power supply. That would leave charging to her own
board. Two cautions remain. 7.3 V is exactly what two full LiFePO4 cells need, so her
board may lean on the adapter for that limit. **Use only this adapter, or one with the
same rating.** And until Pollen confirms it, treat a part that blocks reverse current
as something that could stop charging.

## Milestone 0 · Measure with the cable she came with

Do this before buying contacts. Somebody stays with her throughout, with a hand near
her head in step 4.

1. Compare the adapter's label with the one above. Measure its voltage and polarity
   with nothing attached, then its voltage at 1, 2, 3 and 5 A on an electronic load.
2. Unplug her. Measure the voltage at **her** jack with the robot off, on, and just
   after a full charge. Don't short the leads.
3. Log volts and amps with the robot off, idle, talking, dancing, and charging from
   low.
4. Plug and unplug ten times with torque off, then ten times idle in Play. Watch for
   a restart, a shutdown, lost sound or a motor error.
5. Read each motor's raw error register before and after. The daemon hides the
   voltage error below 7.8 V.
6. Write down the light's colour each time.

Step 4 matters most. The motors are set to switch off on an electrical fault,
which the maker defines as including
[too little power to run](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/).
A bouncing contact might drop her head. The robot also shuts its computer down
when one input is released for about 0.2 s. What drives that input isn't
documented.

| Result | Then |
| --- | --- |
| Restart, shutdown or a new motor error | Stop. She can only be docked switched off |
| The jack is live when unplugged | Exposed contacts need protection on her side |
| The adapter waits to sense a battery | No blocking part in the line. Ask Pollen first |
| Unloaded voltage is above 7.6 V | Stop and find out why |
| All clean | Go on to Milestone 1 |

Don't buy contacts or a base yet. Buy only a 5.5 × 2.5 mm socket and plug on short
thick leads, to put a meter in the line, a [current and voltage meter
board](https://www.adafruit.com/product/5832), any small USB board that can read and
log it, and a [right-angle
plug](https://www.digikey.com/en/products/detail/tensility-international-corp/10-02226/6412241)
to measure. Borrow an electronic load. The meter's own resistance changes the drop
being measured, so take it out for that test.

Ask Pollen three things as well: where charge control sits, whether running while
charging is supported, and whether the jack is live.

## The likely shape

A small printed **boot** sits against the flat back of the foot and plugs into the
existing jack. Its contacts face down. The base holds the matching spring contacts
in a shallow pocket that her foot settles into.

- The foot already tapers and has a flat back, so it can guide itself. Allow
  3–4 mm of lead-in and let the contacts float.
- Her face can point well away from her foot. Mark the back of the boot and the
  base so people line up the foot.
- The boot must come off by hand. Pollen's Hoverboard is due from the end of
  January 2027 and locks to the robot. Whether it charges her isn't stated, and
  its lock may need the same space. Don't finish the shape before then.
- The boot covers the rear USB-C port.

**Space is tight.** In Pollen's published parts the jack's centre is 6.8 mm above
the foot's underside, and the turning shell starts at 16 mm. By its drawing the
candidate plug is 11 mm across, give or take 0.5 mm, so it reaches about 12.3 mm.
None of this has been measured on her. The boot has to rise to about 14 mm there,
leaving 2 mm. The back wall may also cost about 2 mm of plug depth.

## What the first circuit got wrong

| Idea | Why it failed |
| --- | --- |
| Keep added resistance under 60 mΩ | On paper the protection chip and contacts alone add 68–85 mΩ. With leads it is about 100 or more |
| Cut off at 7.8–8.0 V | That is above her 7.6 V limit. A 7.3 V supply may then be too high for the chip to switch back on |
| Rely on the chip's short-circuit trip | It trips at 21.9 A. A 5 A adapter would probably never get there, and metal bridging the contacts could draw 4 A and heat them |
| An 11 mm boot | The plug doesn't fit under it |
| A series Schottky diode | It takes 0.4 V from a supply with almost none to spare |

The next attempt needs a current limit near the measured load and a thermal
cut-off at the contacts. Candidates worth testing, not buying yet:

- [Mill-Max magnetic spring
  contacts](https://www.digikey.com/en/product-highlight/m/millmax/878-series-maxnetic-spring-loaded-connectors),
  7.2 A and 25 mΩ a pin. Wire four as + − − +, so turning them round is harmless.
- [TI TPS25947](https://www.ti.com/lit/gpn/tps25947), with a current limit you can
  set. Its over-voltage window has the same problem as before.
- A thermal cut-off at the contacts. The [77 °C
  part](https://www.digikey.com/en/products/detail/bourns-inc/SE77AAA/24635051) opens
  at 72–82 °C, well above the bench limit below, so look for a cooler one.

**Protecting a 7.3 V supply against 7.6 V is unsolved.** Common parts are too
coarse, and there may be no gap at all. On a Lite robot somebody's 7.3 V supply
[measured 7.59 V](https://github.com/pollen-robotics/reachy_mini/issues/589). Set
the limits only after Milestone 0, as an allowed voltage drop at the current she
really draws.

## Milestone 1 · Bench, no robot

- Measure the contacts with four wires over 50 matings, warm and cold.
- Run 30 minutes at the measured load, then at its peak. Stop above 30 °C over room
  temperature.
- Check that an empty base is dead. Drop a coin and a paperclip on it. Reverse the
  supply. Short the output through a limit.
- Bridge the contacts with a resistor drawing 2–4 A. Something must cut it off.
- Set down a 1.5 kg dummy 200 times by hand, without looking carefully.
- Lift the dummy. The base must stay on the table.

A base with no electronics can be printed and tried under her at any time. Test
body turns, head travel and how easily people hit the pocket.

## Milestone 2 · Loopy, with somebody present

1. **Off.** Compare volts and amps with her own cable for 30 minutes.
2. **On, idle, torso locked.** Dock and lift 20 times. This needs the writer's hold
   from the [pickup plan](pickup-and-power-plan.md) and a trial switch that keeps it
   on. Otherwise putting her down frees her torso. Build that first.
3. **On, talking, torso locked.** Then one full charge.
4. **Torso free.** Only after the rest passes. A turn pushes back on the foot and
   could rock the contacts.

Charging unattended is a separate decision, after at least five clean attended
charges.

**Stop and go back to the cable if:** the polarity or voltage isn't what was
measured, an empty base is live, her input leaves 6.8–7.6 V, anything smells,
sparks, pits or discolours, she restarts or drops torque, a new motor error
appears, or the battery area is warmer than with the cable.

## What Loopy knows about it

The base works with no help from her. [Pickup and power](pickup-and-power-plan.md)
adds what she can say: she was set down, and the voltage at her motors rose. That
is power, not proof of charging. Without a rise she can't tell the base from a
table. So she asks somebody to look only if they have just said that she's on the
charger. She never names a percentage.

## Considered and left out

- **Wireless charging.** Common receivers handle 15 W or less against a 36 W
  adapter, and the coil would warm the space under the battery.
- **Contacts wired inside.** The same risks, beside the battery.
- **Swapping batteries.** Three screws, a connector and tape every time.
- **A plug fixed in the base.** Lifting her would lever the jack.
- **USB-C.** That port is an output. One supplier's guide says otherwise and Pollen
  says it doesn't charge.
