# Think differently, build accordingly.

Butterfly is a stability layer for long-running AI. It keeps a model steady, in character, and safe over long conversations, by correcting drift from the inside instead of fencing it in from the outside.

[See it work](#sim) [Work with me](#join)

## AI models drift. Butterfly keeps them steady.

No correction With Butterfly Dashed: baseline

No correction: Drifting With Butterfly: steady t = 11s of 30s

An illustration of the idea, not measured data. Both lines get the same random pushes. It runs 30 seconds, then resets.

## Why now

AI is moving from answering one question to running for hours and weeks. Fixed rules can be argued around, and they can’t tell when they’ve stopped fitting. A system that is the only judge of its own health has a blind spot. Long-running AI needs a stability layer.

### Rules that earn their place

Every behavioral rule has a strength. It grows when it helps and fades when it doesn’t.

### A persona that stays itself

A periodic check pulls personality traits back before they run away.

### Learn only when it’s needed

Good responses skip learning. Only poor ones trigger new rules, so the rule set never bloats.

It sits above the model, so there’s no retraining and it works with any LLM. The prototype runs on a single consumer GPU.

## The whole package

Tap a layer to see what it is and how far along it is. The statuses are honest.

Working prototype

### A self-correcting core

Three cooperating methods keep behavior steady: reinforced rules, a periodic personality check, and a gate that learns only when something goes wrong. Built and running on local models.

## What it means for you

### What you get

Two papers, a reference design with exact parameters, and a structured test plan.

### What I’m asking for

Read them and tell me where they break.

## Where things honestly stand

### Working today

- A prototype of the loop with drift measurement
- Two personas on local models
- The core methods, published in a white paper

### Not yet shown

- Resistance to determined attackers
- Results at scale or on larger models
- Independent replication

A structured ablation study is planned to measure what each part contributes. This is an architecture to test, not a finished solution.

## The vision

Safety shouldn’t be a fence around an AI. It should be part of how it holds its own character, watched from the outside by small, simple checkers, with a leash that never fully comes off. Nothing human-made deserves complete trust, so the goal is a system designed for fallibility, not perfection.

Jobs showed us how to think differently. Woz showed us it takes engineering to make it real. It takes both.

## Work with me

The most useful thing you can send is “here’s where it breaks.” Pick the role above that fits, then get in touch.

**\[add contact\]** · \[add white paper link\] · \[add GitHub link\]

Butterfly, by Rich (BattleRezd).