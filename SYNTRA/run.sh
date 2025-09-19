#!/bin/bash

python evaluate.py -ds playgol_v2 -mi gpt-4o-mini-2024-07-18 -exp ATC -c 4 -s 8 -temp 1 -outpath ./outputs/playgol_programs.json
python select_ambig_problems.py -dsp playgol_v2 -dsop ./data/playgol_v2_ambig.jsonl -pp ./outputs/playgol_programs.json -pop ./outputs/playgol_programs_ambig.json
python transductive_program_selection.py -ds playgol_v2_ambig -pf ./outputs/playgol_programs_ambig.json -cr maximin -mi gpt-4.1-2025-04-14

# python evaluate.py -ds mbpp_plus_51_cases -mi gpt-4o-mini-2024-07-18 -exp ATC -c 4 -s 8 -temp 1 -outpath ./outputs/mbpp_plus_programs.json
# python select_ambig_problems.py -dsp mbpp_plus_51_cases -dsop ./data/mbpp_plus_ambig.jsonl -pp ./outputs/mbpp_plus_programs.json -pop ./outputs/mbpp_plus_programs_ambig.json
# python transductive_program_selection.py -ds mbpp_plus_ambig -pf ./outputs/mbpp_plus_programs.json -cr maximin -mi gpt-4.1-2025-04-14
