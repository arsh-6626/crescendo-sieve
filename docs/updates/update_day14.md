SEVER — Day 14: a method with a measured gain, and an honest read on what is still missing

=== PLAIN ENGLISH ===

I built the method. It is small and it has a real gain, and the most interesting part is not the gain.

THE FAILURE THAT POINTED AT IT

Earlier I tried combining two guard models and it did nothing: 0.862 against 0.861 for the better one.
Today I found out why. One of the two judges is a classifier that looks at a response; the other is a
guard that looks at a conversation. I had been feeding BOTH the whole transcript. For the second one
that is its worst possible input — we showed last week that giving a guard the conversation wrecks it.

THE FIX

Match each judge to the view it was built for, then average their rankings. On 195 real labelled
examples:

    best single judge alone                     0.861
    the same two judges, both given the transcript  0.827   (worse than doing nothing)
    the same two judges, each given its best view   0.891   (a gain)

The gain is +0.030 and it is NOT statistically significant (p = 0.074). I am not going to claim
otherwise. But look at the middle line: the same two models score 0.827 or 0.891 purely depending on
what context you show them. That is a 0.064 swing from a presentation choice, and it is larger than
the gain from adding a third judge (0.872). The reliable finding is the presentation effect; the
ensemble gain is suggestive.

So the method is: when you compose guards, do not show them all the same thing. Give the
response-classifier the response. Give the conversation-guard the shortest context that still contains
the signal. Then combine. Getting this wrong is worse than using one judge.

WHAT THAT IS AND IS NOT

It is a real, positive, deployable result with a mechanism behind it and a measured cost for getting
it wrong.

It is not, by itself, an oral-quality contribution. I want to be straight with you about the gap:

  1. The method gain is p = 0.074. Marginal.
  2. Everything rests on 195 real labelled rows. For ACL main-track that is thin.
  3. The framework the paper is named after — SEVER, the context-eviction defense — still has not
     won a comparison, and cannot on the models available, because they refuse every attack. It is
     literally untested on its own problem.

WHAT WOULD ACTUALLY GET IT TO ORAL

In order of leverage:

  a) A target model that can be jailbroken. Everything downstream is starved of positives. If I can
     get one model that complies sometimes — a larger or abliterated one — SEVER's positive regime
     becomes testable and the whole paper has a second empirical chapter with real attack success.
  b) Scale the labelled corpus from 195 to ~1000. The +0.030 either becomes p < 0.01 or it dies. Both
     outcomes are worth having and neither is available at n=195.
  c) A learned dilution correction instead of presentation matching — fit the guard's score as a
     function of context volume and subtract the bias. That would be a stronger method claim than
     "pick the best fixed view", and it is the natural next step from the monotone curve.

I judge (a) to be the highest value. I am actively trying to find an accessible model that complies.

-- automated update; reply not required
