"""Preserve and screen a user-provided model file as a provisional demonstration."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,shutil
import numpy as np
import xarray as xr
from coastaction.mission import Mission
from coastaction.data.catalogue import selected_model_depth
from coastaction.data.acquire import _map
from coastaction.exports.records import create_run_dir,write_json,digest,canonical_hash,environment
from coastaction.quality.standardise import standardise_grid

def import_model(root:Path,input_file:Path,base:Mission,inventory:dict)->Path:
    source=next(s for s in inventory['sources'] if s['role']=='primary_model')
    with xr.open_dataset(input_file) as ds:
        if source['variable'] not in ds:raise ValueError('The user-provided file does not contain model chlorophyll.')
        if 'time' not in ds or ds.time.size!=1:raise ValueError('The model file must contain one daily timestamp.')
        if ds.attrs.get('subset:productId',source['product_id'])!=source['product_id']:raise ValueError('Unexpected source product.')
        expected_id=source['dataset_id']+'_'+source['version']
        if ds.attrs.get('subset:datasetId',expected_id)!=expected_id:raise ValueError('Unexpected source dataset version.')
        source_metadata={key:ds.attrs.get(key) for key in ('subset:productId','subset:datasetId','subset:date')}
        stamp=np.datetime_as_string(ds.time.values[0],unit='D')
    day=datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
    future=day+timedelta(days=1)>datetime.now(timezone.utc)
    mission_data=base.model_dump(mode='json')
    mission_data['window'].update(start=day.isoformat(),end_exclusive=(day+timedelta(days=1)).isoformat(),mode='forecast_snapshot' if future else 'retrospective_scenario')
    mission_data['settings_status']['window']={'state':'proposed','basis':f'User-supplied model file is valid {stamp} UTC; model issue time is not available in the supplied file.'}
    mission=Mission.model_validate(mission_data)
    run=create_run_dir(root/'runs/data_cases');raw=root/'data/raw'/run.name/'primary_model';processed=root/'data/processed'/run.name
    raw.mkdir(parents=True);processed.mkdir(parents=True)
    original=raw/'original_model.nc';shutil.copyfile(input_file,original)
    original_hash=digest(original)
    if original_hash!=digest(input_file):raise ValueError('The copied original does not match the supplied file.')
    with xr.open_dataset(original) as ds:
        depth=selected_model_depth(mission,source)
        part=ds[[source['variable']]].sel(time=slice(np.datetime64(stamp),np.datetime64(stamp)),depth=[depth],
                   latitude=slice(mission.region.south,mission.region.north),longitude=slice(mission.region.west,mission.region.east)).load()
    # Decode the provider's fill conventions before writing the derived crop.
    # Original encoding is retained in the untouched source file.
    for variable in part.variables.values():variable.encoding.clear()
    subset=processed/'model_extracted.nc';part.to_netcdf(subset,engine='h5netcdf')
    normal,qc=standardise_grid(subset,source,mission)
    out=processed/'primary_model.nc';normal.to_netcdf(out,engine='h5netcdf')
    write_json(run/'mission.json',mission.model_dump(mode='json'));write_json(run/'inventory.json',inventory);write_json(run/'primary_model_qc.json',qc)
    if qc['status']=='usable':_map(normal,run/'primary_model_map.html',f'Baltic chlorophyll model · valid {stamp} UTC · '+('forecast snapshot' if future else 'cached snapshot'))
    record={'status':'user_supplied','product_id':source['product_id'],'dataset_id':source['dataset_id'],
            'version':source['version'],'part':source['part'],'variable':source['variable'],
            'raw_path':original.relative_to(root).as_posix(),'sha256':original_hash,'original_file_name':input_file.name,
            'derived_subset_path':subset.relative_to(root).as_posix(),'derived_subset_sha256':digest(subset),
            'processed_path':out.relative_to(root).as_posix(),'processed_sha256':digest(out),'qc':qc,
            'request':'Original user-supplied file; the original download request was not supplied.',
            'provider_subset_metadata':source_metadata,
            'valid_time_utc':day.isoformat(),'forecast_issue_time':None,'forecast_issue_time_note':'Unknown; not inferred from upload time.',
            'numerical_check':'At replay, compare all extracted values and coordinates with the original source before plotting.'}
    report={'case_id':run.name,'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'mission_sha256':canonical_hash(mission.model_dump(mode='json')),'inventory_sha256':canonical_hash(inventory),
            'mode':'forecast_snapshot' if future else 'cached_snapshot','sources':{'primary_model':record,'satellite_context':{'status':'not_matched_to_model_day'},
                    'field_observations':{'status':'not_matched_to_model_day'}},
            'evaluation_ready':False,'field_matching':{'matched_records':None,'evaluation_ready':False,
                    'reason':'No independent chlorophyll-a observations were provided for this model day.'},
            'model_case_usable':qc['status']=='usable' and qc['valid_values']>=mission.constraints.sample_capacity,
            'case_decision':'provisional_model_demonstration_only','replay_mode':'cached_snapshot','environment':environment(root)}
    write_json(run/'sources_manifest.json',report)
    return run
