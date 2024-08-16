# Rare-sounds-project
In this project we do some exploration of models for detecting rare sounds like glass, gun shot or scream.

## This repository has dependency on thunder
https://gitlab.com/synsense/thunder-experiments/thunder

## This repository uses the data set
https://spinystellate.office.synsense.ai/research/datasets/mivia-audio-events

## Instructions to run the demo on Xylo HDK:
- build the environment based on the the yaml file in `demo/`
which includs all equired packages and dependencies 

- run demo/demo_SynNet.py with Xylo HDK connected
- during Configuring AFE it is important to keep silent with minimal environment noise
- when the white frame is dispalyed play Rare sound audios
- it's suggested to play audios by a speaker with max volume and very close to Xylo HDK
- in case of `Xylo timeout error` unplug and replug the xylo



