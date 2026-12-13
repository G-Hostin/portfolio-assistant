---
lang: en
title: "Soft skills"
status: short          # short version of 2026-10-07; long version: docs/p15/textes-longs/
updated: 2026-10-07
skills:
  - id: critical-thinking
    name: Critical thinking
    evidence: [brain-mri]
  - id: rigor
    name: Rigor
    evidence: [lunar-lander]
  - id: business-sense
    name: Business sense
    evidence: [credit-scoring]
  - id: fast-learning
    name: Fast learning
    evidence: [brain-mri, lunar-lander]
  - id: communication
    name: Plain explanations
    evidence: [work-cf2i]
  - id: autonomy
    name: Autonomy
    evidence: [work-webrio]
---

## Critical thinking

Before trusting the 0.986 AUC on the brain MRIs, I checked what the model was looking at: 96%
of the "normal" images were top views.

## Rigor

My DQN agent passed the 200 mark on average but still failed one landing in four. I pitted
PPO against it and judged on the worst run, not the average.

## Business sense

In credit scoring, a missed default costs ten times more than a good client turned down. I
set the decision threshold (0.53) on that cost.

## Fast learning

In two months I went from my first neural network to a ResNet18 fine-tuned on MRIs and a PPO
agent averaging 258 over 100 landings (target: 200).

## Plain explanations

At CF2i I run regular sessions so the teams actually use the generative AI tools I rolled
out.

## Autonomy

I started Webrio in 2021 and run it on my own, from the sale to the launch: 60+ clients.
