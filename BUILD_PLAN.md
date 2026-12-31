# MTG Table Scanner: Build Plan

## What this is

A web app for a phone. The user points the camera at a table during a game of Magic: The Gathering. Skewed outlines appear around the cards it finds, and it tries to identify each one in the background. Tapping an outline shows one of three things:

- the card (success)
- "Scanning..."
- "Failed to Identify"

**Version 1 works if** the user can identify cards on the table well enough that he doesn't have to get up and hold the phone over them.

## Decisions already made

- Input is a live camera view. The user taps a card.
- The card name matters most. The exact printing is a bonus.
- Card pool is every Magic card, from Scryfall data.
- Web app first, so many devices are easy to test. Primary test device is an iPhone.
- Development machine is Windows with an NVIDIA RTX 4070 laptop GPU.
- Just the user for now, then his playgroup, then maybe the public.
- If recognition turns out not to work well, the project gets scrapped. That is why the risky parts come first.

## How to work

- Do one step at a time. Stop at each **CHECK IN** and wait for the user before starting the next step.
- Build only what the current step asks for. No extra features, no early scaffolding for later steps.
- Commit and push after each working change.
- Report real measurements. If something works badly, say so plainly.
- Don't make product or design choices that aren't listed here. Ask.

---

## Phase 1: Is it possible?

### Step 1. Camera test page

One static HTML page, no framework. It answers: how sharp an image can a web page get from this iPhone?

Phone browsers only allow camera access over HTTPS, so host it somewhere with HTTPS. GitHub Pages is the default choice because every push updates it. Check with the user before making a repo public.

The page should:

- Open the rear camera with `getUserMedia`, asking for 4K, then 1080p, then 720p, and show the resolution actually delivered (`videoWidth` x `videoHeight` and `track.getSettings()`)
- Show what `track.getCapabilities()` reports, including whether `zoom` is there. If it is, add a zoom slider that uses `applyConstraints`
- List the available rear cameras and allow switching between them
- Have a button that saves the current video frame at full resolution
- Have a second button that takes a photo through `<input type="file" accept="image/*" capture="environment">` and shows its resolution. This is the fallback if live video is too soft

**CHECK IN:** the user opens it on his iPhone at a table and reports the numbers.

Rough estimate of card width from 3 feet away, unzoomed, to compare against:

| Feed | Card width |
|---|---|
| 720p | ~57 px |
| 1080p | ~86 px |
| 4K | ~170 px |

### Step 2. Test photos

The user captures 20 or more images from his normal seat with the Step 1 page. Use saved video frames, plus some fallback photos for comparison. Include sleeved, foil, tapped, upside-down and far-side cards.

Write a small local tool where he clicks the four corners of each card and types its name. Save the results to a JSON file.

These images are the test set for everything after this. Keep them out of the public repo unless he says otherwise.

**CHECK IN:** confirm the labels look right.

### Step 3. Matching test

A Python script on the PC, not in the web app. It answers: given a card's corners, can we name the card?

1. Download Scryfall's **Unique Artwork** bulk file: https://scryfall.com/docs/api/bulk-data. Read Scryfall's API docs first and follow their rules on headers and request rates.
2. Start small: images for the cards in the test set plus about 2,000 random others. Cache every image locally. Never download the same one twice.
3. Use the labeled corners to warp each card to a flat rectangle (OpenCV perspective transform).
4. Compare two matching methods:
   - perceptual hash, as a simple baseline
   - image embeddings from a small pretrained vision model, with nearest-neighbor search
5. Try all four rotations of each card, since cards may be tapped or facing the other player.
6. Shrink and blur the reference images to roughly match the test images before comparing.
7. Handle cards with more than one face or an unusual layout, or list them as skipped.

Print for each test card: the correct name, the top 5 guesses, the match scores, and the card's width in pixels. Then print the totals for each method, for video frames and photos separately.

Once the small set works, rerun against the full Unique Artwork set. It holds tens of thousands of images, so tell the user the estimated download size first. The full set is the result that counts, because more cards means more chances to be wrong.

**CHECK IN: KEEP OR SCRAP.** Show the results and let the user judge. If the video frames fail but the photos work, the options to raise are a native iPhone app or a take-a-photo flow.

---

## Phase 2: Make it an app

Only start this after the user says to keep going. Revisit this phase with him first, because Phase 1 results will change it.

### Step 4. Find the cards automatically

Detect card corners in the test images without help, and compare against the hand-labeled corners. Try plain OpenCV contour detection first. If it struggles with sleeves, playmats or overlapping cards, move to a small trained model. Check the license of any model before using it.

**CHECK IN**

### Step 5. Live outlines

Run detection on the live camera view and draw the skewed outlines. Keep them steady from frame to frame. No identification yet.

**CHECK IN:** the user tries it at a real table.

### Step 6. Background matching and tap

Match each detected card in the background. Keep a result attached to its outline as the camera moves, and combine several frames before settling on an answer. Tapping an outline shows the card, "Scanning..." or "Failed to Identify".

Open question for the user at this point: run matching on the phone or on a server.

**CHECK IN**

### Step 7. Printings

Narrow the result to a printing where possible. Printings that share the same art probably can't be told apart from across a table. Ask the user how he wants those shown.

**CHECK IN**
