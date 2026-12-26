"""Reproduce the stream forecasts from the validated local stage 2 profile."""
from argparse import ArgumentParser
from spotify_forecast.learning import ROOT, confirm, train_models
from spotify_forecast.panel import extract

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate",action="store_true",help="Evaluate the frozen 28-day window")
    args=parser.parse_args()
    profile=next((ROOT/"artifacts/stage2/profile").glob("profile-*-full.json"),None)
    if profile is None:
        parser.error("Run the full source profile first. See docs/stage2_baselines.md.")
    extract(profile)
    train_models()
    if args.evaluate:
        confirm(profile)
