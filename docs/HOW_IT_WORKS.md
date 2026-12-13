# How This Thing Actually Works

Okay, so here's the deal. This is a chess engine that teaches itself. Nobody shows it any grandmaster games, and nobody tells it "a queen is worth 9 points." It only knows the rules. Then it plays against itself thousands of times and slowly gets less bad.

This is the same idea DeepMind used for AlphaZero. Ours is a much smaller version, but the moving parts are the same. Let me walk you through them.

---

## How to run it

Run all of these from the project folder (the one that contains `engine/`).

**1. Install the dependencies** (Python 3.10 or newer):

```
pip install -r requirements.txt
```

**2. Train it:**

```
python -m engine.train
```

Every round it prints how the self-play games went and how the training losses are doing, then saves the brain to `checkpoints/latest.pt`.

**3. Play against it:**

```
python -m engine.play
```

It loads `checkpoints/latest.pt` if it's there. If not, you play an untrained brain. You are always White. Type moves the way they're written in chess books (`e4`, `Nf3`, `exd5`, `O-O`, `e8=Q`).

**Changing settings.** There are no command-line options. Every setting lives in `engine/config.py`: edit the default there and run the command again. Some common ones:

- **Pick up training where you left off:** set `resume = True`. It continues from `checkpoints/latest.pt`.
- **Make the engine think longer:** raise `num_simulations`. This also slows down training, because self-play uses the same setting.
- **Quick test run** to check that training works end to end: try `iterations = 2`, `games_per_iteration = 2`, `num_simulations = 20`, `batch_size = 64`. Put the real values back afterwards.

The full list is in [the table below](#the-knobs-you-can-turn-engineconfigpy).

---

## The two main characters

There are really just two things going on.

**1. The brain (the neural network)**

You show it a chess position and it gives you two answers right away, without thinking ahead:

- **"Which moves look good?"** It gives each legal move a score, like "e4 looks 30% promising, d4 looks 25%, h4 looks 1%..." This is called the **policy**.
- **"Who's winning?"** A single number between -1 and +1, from the view of whoever's turn it is. +1 means "I'm definitely winning," -1 means "I'm toast," 0 means "about even." This is called the **value**.

Think of it as gut instinct. It's fast, but it's just a first impression.

**2. The thinker (the search, called MCTS)**

Gut instinct alone makes silly mistakes. So before every move, the engine *thinks ahead*: "If I play this, they'll probably play that, then I could do this..."

But chess has way too many possibilities to check everything. So the search asks the brain for help:

- The brain's **"which moves look good"** answer tells the search where to look first. Moves that look dumb barely get checked.
- The brain's **"who's winning"** answer means the search doesn't have to play every line to checkmate. It can stop a few moves deep and ask "so, how does this look?"

After thinking, the search comes back with a better move choice than the brain's gut feeling would have given.

> **The short version:** the brain is fast intuition, the search is slow careful thinking. The search uses the intuition to think faster, and the intuition learns from the search's conclusions.

---

## How it learns (the loop)

This is the cool part. Training is just this loop, over and over:

```
  ┌──────────────────────────────────────────┐
  │                                          │
  ▼                                          │
Play games against itself  ──►  Save every position  ──►  Train the brain
(using brain + search)          + what the search            on those notes
                                 picked + who won
```

1. **Play.** The engine plays a full game against itself. For every move, it thinks with the search.
2. **Take notes.** For every position in the game, it writes down:
   - what the search ended up preferring ("after thinking, I liked Nf3 most"),
   - and, once the game is over, who actually won.
3. **Study.** The brain trains on those notes:
   - "Your gut said e4, but after thinking you preferred Nf3. Next time, have more of a gut feeling for Nf3."
   - "You thought you were winning here, but you lost. Adjust."
4. **Repeat** with the slightly smarter brain.

Why does this get better instead of going in circles? Because **the search is always a bit smarter than the brain alone**. So every round, the brain learns from something a little better than itself. A better brain makes the search even better, which gives even better notes, and so on. It's basically pulling itself up by its own bootstraps.

It also always has a perfect sparring partner: itself. The opponent is never too easy and never too hard.

---

## Now the details, one file at a time

### `engine/encoding.py`: turning chess into numbers

Neural networks only understand numbers, so we need to translate.

**The board** becomes a stack of 18 layers, each one an 8×8 grid of numbers. Picture 18 transparent sheets stacked on the board:

- 6 sheets for my pieces (one for pawns, one for knights, and so on), with a 1 wherever that piece stands
- 6 sheets for the opponent's pieces
- a few extra sheets for stuff that isn't really "on a square": castling rights, whether this position happened before (for repetition draws), and the counter for the 75-move rule. These just fill the whole sheet with the same number.

**One neat trick:** the board is always shown from the point of view of whoever's turn it is. When it's Black's turn, we flip the board upside down, so "my pawns" always move up. This way the brain doesn't need to learn everything twice (once as White, once as Black). For the brain, White playing e4 and Black playing e5 are literally the same move. It also means there's no "whose turn is it" sheet: after the flip, it's always "my" turn.

**Example: the board after 1.e4.** It's Black's turn, so Black is "me" and the board gets flipped. Here are three of the 18 sheets, with the top row being the far side of the board from me:

```
Sheet 0: my pawns     Sheet 6: their pawns   Sheet 5: my king
. . . . . . . .       . . . . . . . .        . . . . . . . .
. . . . . . . .       1 1 1 1 . 1 1 1        . . . . . . . .
. . . . . . . .       . . . . . . . .        . . . . . . . .
. . . . . . . .       . . . . 1 . . .        . . . . . . . .
. . . . . . . .       . . . . . . . .        . . . . . . . .
. . . . . . . .       . . . . . . . .        . . . . . . . .
1 1 1 1 1 1 1 1       . . . . . . . .        . . . . . . . .
. . . . . . . .       . . . . . . . .        . . . . 1 . . .
```

(`.` means 0.) Black's pawns are really on the 7th rank, but after the flip they sit on "my" 2nd rank, exactly where White's pawns sit at the start. White's e4 pawn shows up on "their" side, four rows from the top. Black's king stays on the e-file, because the flip only turns the board upside down and never swaps left and right.

The other sheets for this position:

| Sheet | Meaning | Value (whole sheet) |
|---|---|---|
| 12 | position seen before? | 0 |
| 13–16 | castling: my kingside, my queenside, their kingside, their queenside | 1, 1, 1, 1 |
| 17 | 75-move counter / 100 | 0 (a pawn just moved, so the counter reset) |

**The moves** need numbers too. The brain has exactly 4672 output slots, one for every move that could *ever* exist. The idea is: "pick up the piece on this square (64 choices), then move it like this (73 choices)." The 73 ways to move are:

- slide in one of 8 directions, 1 to 7 squares (that covers rooks, bishops, queens, kings, pawns, and even castling, which is just "king moves 2 squares")
- 8 knight jumps
- 9 special slots for promoting to a knight, bishop, or rook (promoting to a queen just uses the normal slide slot)

Most of those 4672 slots are nonsense in any given position (like "move 7 squares left from the a-file"). That's fine. We just ignore the illegal ones.

**Example: turning moves into slot numbers.** The squares are numbered a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63, and the slot is `square × 73 + way of moving`. The 73 ways of moving are numbered like this:

- 0–55: slides. Each of the 8 directions gets 7 numbers, one per distance: up = 0–6, up-right = 7–13, right = 14–20, and so on clockwise.
- 56–63: the 8 knight jumps.
- 64–72: underpromotions. Knight = 64–66, bishop = 67–69, rook = 70–72; within each group, capture left, straight push, capture right.

| Move | From square | Way of moving | Slot |
|---|---|---|---|
| White e2–e4 | e2 = 12 | slide up, 2 squares → 1 | 12 × 73 + 1 = **877** |
| Black e7–e5 | flipped: e2 = 12 | flipped: slide up, 2 squares → 1 | **877** (same as e4!) |
| White Ng1–f3 | g1 = 6 | knight jump "2 up, 1 left" → 63 | 6 × 73 + 63 = **501** |
| White a7–a8, promoting to a knight | a7 = 48 | knight underpromotion, straight → 65 | 48 × 73 + 65 = **3569** |

Promoting to a queen (a7–a8=Q) has no special slot: it's just "slide up, 1 square" from a7, which is slot 48 × 73 + 0 = 3504.

### `engine/network.py`: the brain itself

It's a stack of layers that scan the board with small 3×3 windows. That works well for chess, because a fork looks like a fork no matter which corner of the board it's in. The network learns the pattern once and spots it everywhere.

Stack enough of those layers and every square can "see" the whole board.

The layers are "residual" layers, which is a fancy way of saying each layer only learns a small *correction* on top of what came in, instead of starting from scratch. That makes deep networks much easier to train.

At the end, it splits into two heads:

- the **policy head**: 4672 scores, one per move slot
- the **value head**: one number, squished into the range -1 to +1

Both heads share the same body. That helps, because the stuff you notice to pick a good move ("my bishop is hanging") is the same stuff you notice to judge who's winning.

Before handing the move scores to the search, we throw away the illegal moves and rescale the rest so they add up to 100%.

Fun fact: almost all of the network's ~10 million numbers sit in that final policy layer. The "thinking" part in the middle is actually pretty small. Good enough for now, though.

### `engine/mcts.py`: the search

The search builds a tree of positions. By default it does **100 "simulations"** per move. One simulation goes like this:

1. **Walk down.** Start at the current position. At each step, pick a move using a score (more on that below). Keep going until you reach a position you haven't looked at yet.
2. **Ask the brain.** At that new position, ask the brain "which moves look good, and who's winning?" If the game is already over there (checkmate, stalemate...), skip the brain and use the real result.
3. **Walk back up.** Go back up the path and tell every move along the way how it turned out.

**How it picks a move while walking down.** For each move it adds up two things:

- **"How good has this been so far?"** The average result of every time we tried it.
- **"Bonus for being under-explored."** It's big if the brain liked the move but we haven't checked it much, and it shrinks every time we do check it.

So at first, the search follows the brain's hunches. As it gathers real evidence, the actual results take over. A move the brain undervalued can still win the search's attention if it keeps turning out well.

**The sign flip.** Chess is zero-sum: good for me is exactly as bad for you. So when results travel back up the tree, the sign flips at every step. +0.8 for me is -0.8 for you. That's the whole trick, and it's why the code does `value = -value` on every step up.

**Why it can find mate-in-one even with an untrained brain.** Checkmate is checked by the actual rules, not the brain. Once the search tries the mating move, it gets a perfect +1, and it keeps choosing that move from then on.

**Adding a little randomness while practicing.** During self-play, we mix some random noise into the brain's opinions at the very top of the tree. Why? Imagine the brain wrongly thinks a great move is useless. Then the search never tries it, so the engine never learns it's great, and the mistake sticks forever. The noise forces the engine to occasionally take a real look at moves it would otherwise ignore. (When you play against it, the noise is turned off.)

**Picking the final move.** After the 100 simulations, the engine doesn't pick the move with the best average. It picks the move it **visited the most**. Why? A move that scored great after 2 tries is less trustworthy than one that scored pretty good after 80 tries. The search already spends more time on moves that keep looking good, so "most visited" is the move that's both good *and* well-checked.

In the first 30 moves of a self-play game, it picks somewhat randomly (more visits = more likely). That way it doesn't play the same opening every single game. After that, and whenever it plays you, it just picks the most visited move.

### `engine/selfplay.py`: playing against itself

Plays one full game:

1. Think with the search (with noise turned on).
2. Write down the position and how the search spread its visits across the moves.
3. Play a move.
4. Repeat until the game ends. If it's still going after 300 moves, call it a draw.

When the game ends, go back over every saved position and label it with the result, from the view of whoever was to move there: **+1** if they ended up winning, **-1** if they lost, **0** for a draw.

One game gives you roughly one training example per move, so a couple hundred examples.

### `engine/train.py`: studying the notes

All those examples go into a big pile called the **replay buffer**. It holds the latest 50,000 positions, and older ones fall out as new ones come in. That's on purpose: old games were played by a dumber version of the engine, so their notes are less useful.

Training grabs **random** handfuls of 256 positions from the pile. It's random because positions from the same game are too similar to each other, and the brain learns better from a mix.

For each position, the brain gets graded on two things:

- **Move guess:** how close was its gut feeling to what the search ended up preferring?
- **Win guess:** how close was its "who's winning" number to the actual result?

It nudges its weights to do a little better on both. There's also a small pull that keeps the weights from growing huge, which helps the brain avoid memorizing instead of learning (that's the `weight_decay` setting).

One training round looks like:

```
play 10 games  →  add them to the pile  →  do 200 study steps  →  save a checkpoint
```

The checkpoint saves the brain, the optimizer, and the round number, so you can stop and later pick up where you left off with `resume = True` in the config. It doesn't save your other settings: whatever is in `engine/config.py` when you resume is what gets used. The one exception is the brain's size (`res_blocks`, `channels`). If you change it, the old checkpoint won't load, and you have to start fresh.

The replay buffer isn't saved, so after resuming it starts out empty and fills back up during the first rounds.

### `engine/play.py`: playing against it yourself

```
python -m engine.play
```

It loads `checkpoints/latest.pt`. If there's no checkpoint yet, you play an untrained brain (warning: it's terrible, but it'll still spot a mate-in-one). You play White, and `num_simulations` in the config sets how long the engine thinks. When it shows its evaluation, that's how good the engine thinks the position is *for itself*.

---

## The knobs you can turn (`engine/config.py`)

| Setting | Default | What it does, in plain words |
|---|---|---|
| `res_blocks` | 6 | How deep the brain is. More = smarter but slower. |
| `channels` | 64 | How wide the brain is. Same tradeoff. |
| `num_simulations` | 100 | How long it thinks per move, both in self-play and against you. More = stronger but slower. AlphaZero used 800. |
| `c_puct` | 1.5 | How curious the search is. Higher = tries more different moves. |
| `dirichlet_alpha` | 0.3 | What the random practice noise looks like. Lower = focuses the noise on a few random moves. |
| `dirichlet_eps` | 0.25 | How much noise gets mixed in (25%). |
| `games_per_iteration` | 10 | Games played before each study session. |
| `temp_threshold` | 30 | How many opening moves get picked with some randomness. |
| `max_plies` | 300 | Games longer than this count as draws. |
| `iterations` | 100 | How many rounds (play + study) one training run does. |
| `resume` | False | Continue from `checkpoints/latest.pt` instead of starting a fresh brain. |
| `buffer_size` | 50,000 | How many positions the note pile holds. |
| `batch_size` | 256 | Positions per study step. |
| `train_steps_per_iteration` | 200 | Study steps per round. |
| `lr` | 0.001 | How big each learning nudge is. |
| `weight_decay` | 0.0001 | That "don't let weights get huge" pull. |
| `checkpoint_path` | `"checkpoints/latest.pt"` | Where the brain is saved and loaded from. |
| `device` | GPU if available | `"cuda"` or `"cpu"`. Picked automatically. |

---

## Honest expectations

This is a simple version, and it's **slow**. Every single simulation asks the brain about one position at a time, so the GPU is mostly sitting around bored. In the first rounds, the brain mostly learns which moves are legal and that having more pieces is good. Real strength takes many thousands of games.

If you want to make it better, here's what helps most, roughly in order:

1. **Ask the brain about many positions at once** instead of one by one. This is the big speed win.
2. **Play many self-play games in parallel.**
3. **Keep the search tree after a move** instead of starting from scratch every time.
4. **Show the brain the last few positions**, not just the current one. That's what AlphaZero did.
5. **Shrink the giant policy layer** and put more of the brain into the middle part.
6. **Track progress** by having new versions play against old ones, or against Stockfish on a low level.
7. **Tweak how unexplored moves get scored.** Right now they're treated as "even" (0), and starting them slightly lower often makes the search sharper.
8. **Lower the learning rate** as training goes on.

---

## If you want to go deeper

- Silver et al., 2018, *Science*: the AlphaZero paper
- Silver et al., 2017, *Nature*: AlphaGo Zero, where this training loop comes from
- Grill et al., 2020: why the search actually counts as "improving" the brain's choices, if you like the math
