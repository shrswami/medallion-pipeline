import os
import sys
sys.path.insert(0, os.path.abspath('.'))
import agents.orchestrator as orch


def fake_run_supervisor(tools, phase_goal, phase_name, run_id):
    print('fake called')
    for tool in tools:
        print('calling', tool['name'])
        tool['func'](phase_goal)
    return {}

orch._run_supervisor = fake_run_supervisor
orch.profile_multiple_datasets = lambda uploaded_files, run_id, description: '/tmp/profile.json'
orch.generate_bronze_sttm = lambda profile_path_arg, run_id, description: '/tmp/bronze.csv'

state = orch.run_until_bronze_sttm(['c:/tmp/data.csv'], 'hi')
print(state)
