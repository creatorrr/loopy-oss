# Compare decision services, not provider slogans

The common interface is **observable state + a bounded question → a normalized proposal**. It is not a promise that all services accept the same JSON wire format. All adapters are read-only producers during E01; speech and actuation stay in the existing runtime.

| Candidate | Starting point | Pin and check before execution | Experimental role |
|---|---|---|---|
| Local Qwen | Current `research/structured-reads/` service, typed `/v1/systemone` reads | Checkpoint path/hash, quantization, llama.cpp build, hardware, prompt cache, concurrency, image extension support | Fast cue/attention candidate; local resource contention matters |
| OpenAI Luna | `gpt-6-luna` through Responses, separately labeled `none`/`low` reasoning arms | Account access, returned model, SDK version, request settings; older `gpt-5.6-luna` is a distinct arm | Text decisions; image-only extension in E03 |
| Jev | `POST https://api.typesafe.ai/v1/systemone`, explicit `jev-1.13.0` if still available | Model/version, typed question schema, normalization, text-language performance | Typed text-state decisions |
| Cerebras | Select an actually available hosted model before the run | Exact model ID, model capabilities, API/SDK version, structured-output support and deployment region | Text decisions at an empirically measured deadline |
| Rules/lookup | Explicit deterministic policy over the same supplied facts | Policy revision/hash | Mandatory lower-complexity baseline |

Here, local Qwen means inference on the existing workstation unless the run manifest explicitly names another deployment host. It is not evidence that the same checkpoint fits or performs well on the robot's onboard computer. Record transport to the robot and realistic shared compute load.

Official Luna documentation currently lists text/image input and structured output; it does not make this an audio-native decision service. Both Luna IDs above have public model pages, but account-specific access and measured latency remain untested. [S12](sources/SOURCES.md#s12)

Jev's documented state is text/JSON. Its choice `criteria` maps each option to its meaning; question IDs are not a place to hide task instructions. The local Qwen implementation's extensions are not evidence that hosted Jev accepts images or identical fields. Normalize the returned choice/probabilities without comparing their raw confidence scale to another model's. [S10](sources/SOURCES.md#s10), [R03](sources/SOURCES.md#r03)

Cerebras is a serving platform, so “Cerebras vs Qwen” is underspecified until the hosted model is pinned. Discover capabilities using its documented model list and check the actual account path. A model's advertised generation throughput does not measure our complete-decision latency. [S11](sources/SOURCES.md#s11)

## Adapter contract

1. Receive the case's `input` object only. It contains the question, permissible answer meanings and observable state. Do not send the gold file, rationale, expected answer or synthetic result example.
2. Map each option's full semantics into the provider's native schema. Return one of the exact option keys. Make ambiguity/reacquisition an explicit option where relevant.
3. Start the common clock when evidence is available, before serialization/queueing. Record request-send separately. Terminal time is after complete parsing/validation or at the terminal timeout/error.
4. Validate the choice locally. A parsable response with an unknown option is invalid. Do not repair a response using the gold answer. Record the original response securely in the run workspace if useful, separate from any household media.
5. Emit the normalized result row described in [RESULT_FORMAT.md](templates/RESULT_FORMAT.md). One row per planned case per run/condition, including terminal failures. Keep any retry inside its original case deadline.
6. When integrating with the robot, attach evidence IDs, generation, expiry and target grounding. A model's answer does not itself grant motion ownership.

## What to hold fixed

Use equivalent evidence, instruction semantics and output options. Match concurrency and event arrival rates; interleave request order. Separate warm/cold and cache hits/misses. Fix prompt after development cases, with at most one targeted repair before fresh confirmation. Record end-to-end response time including local ASR/feature-extraction upstream of the evidence-ready boundary in E03/E04.

Screen at concurrency one to compare complete decisions, then stress the finalists under the actual deployment workload. Do not run multiple local checkpoints simultaneously unless that is the intended deployment condition. Compare reasoning modes as separate conditions, never silently pool them.

## Deliberately deferred

This bundle includes no API client, secrets, live model calls or endpoint-specific robot tools. Provider adapters are a small preparation task in the existing repo. Missing access is BLOCKED. A future automatic fallback between providers must be tested for state/version continuity and changed output semantics before it can control behavior. Paying for more parallel inference cannot bypass a single effect authority.
