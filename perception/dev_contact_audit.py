"""Independent read-only contact/penetration scoring after complete simulation."""
import argparse,json
from pathlib import Path
import numpy as np
from perception.dev_identity_pipeline import sha,dump

LIMITS=dict(max_penetration_m=.002,min_hold_bilateral_fraction=.95,max_hold_table_contact_fraction=.01,contact_force_presence_N=.1,max_contact_buffer_count=128)

def evaluate(rows,legacy_pass):
    phases={}
    for phase in dict.fromkeys(r['phase'] for r in rows):
        subset=[r for r in rows if r['phase']==phase];forces=np.array([r['contact_force_matrix_w_N'] for r in subset]);norm=np.linalg.norm(forces,axis=-1);seps=[v for r in subset for v in r['contact_min_separation_m'][:2] if v is not None];active=norm>LIMITS['contact_force_presence_N']
        phases[phase]=dict(samples=len(subset),median_normal_force_N=np.median(norm,axis=0).tolist(),p95_normal_force_N=np.quantile(norm,.95,axis=0).tolist(),max_normal_force_N=norm.max(axis=0).tolist(),bilateral_contact_fraction=float((active[:,0]&active[:,1]).mean()),table_contact_fraction=float(active[:,2].mean()),max_finger_penetration_m=max(0.,-min(seps)) if seps else 0.,max_buffer_count=max(sum(r['contact_counts']) for r in subset))
    if 'hold' not in phases or 'observe_clear' not in phases:raise ValueError('Complete hold and withdrawal required')
    grip=[p for p in ['close','lift','hold','transport','lower_place'] if p in phases];worst=max(phases[p]['max_finger_penetration_m'] for p in grip)
    checks=dict(legacy_lift_place_withdraw=bool(legacy_pass),max_contact_penetration_below_2mm=worst<=LIMITS['max_penetration_m'],hold_bilateral_contact_at_least_95pct=phases['hold']['bilateral_contact_fraction']>=LIMITS['min_hold_bilateral_fraction'],hold_no_table_contact=phases['hold']['table_contact_fraction']<=LIMITS['max_hold_table_contact_fraction'],withdraw_no_finger_contact=phases['observe_clear']['bilateral_contact_fraction']==0. and max(phases['observe_clear']['max_normal_force_N'][:2])<LIMITS['contact_force_presence_N'],contact_buffer_not_saturated=max(p['max_buffer_count'] for p in phases.values())<LIMITS['max_contact_buffer_count'])
    return dict(limits=LIMITS,checks=checks,physical_contact_qualified_success=all(checks.values()),phases=phases,max_grasp_phase_penetration_m=worst,force_definition='PhysX normal contact forces, not full friction wrench',contact_geometry='simulator collision geometry, not RGB contact truth',evaluation_only=True,not_used_by_control=True)

def run(path):
    path=Path(path);report=json.loads((path/'report.json').read_text());rows=[]
    for phase in report['phases']:rows.extend(json.loads((path/(phase+'_physics.json')).read_text()))
    if not rows or 'contact_force_matrix_w_N' not in rows[0]:raise ValueError('No measured contact data')
    result=evaluate(rows,report['single_trial_pass']);result.update(source_report_sha256=sha(path/'report.json'),implementation_sha256=sha(__file__),samples=len(rows));dump(path/'contact_audit.json',result)
    print('CONTACT_AUDIT',path,result['physical_contact_qualified_success'],result['checks'],result['max_grasp_phase_penetration_m'],flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('trial',type=Path);a=p.parse_args();run(a.trial)
