"""Compare genuinely matched model, satellite and in-situ evidence.

The output keeps source layers and unmatched records separate. Matching is a
screening rule, not proof of independent scientific validation.
"""
from datetime import timezone
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def validate_policy(policy):
    if policy.get('temporal_rule')!='same_utc_day':raise ValueError('Unsupported temporal matching rule.')
    if policy.get('satellite_aggregation')!='area_weighted_mean_native_pixel_centres_in_model_cell':raise ValueError('Unsupported satellite aggregation.')
    if not 0<=policy.get('minimum_satellite_valid_fraction',-1)<=1:raise ValueError('Invalid satellite coverage fraction.')
    if policy.get('maximum_field_distance_m',0)<=0 or policy.get('maximum_field_depth_difference_m',-1)<0:raise ValueError('Invalid spatial/depth tolerance.')
    if policy.get('field_measurement')!='CPHL' or policy.get('accepted_value_qc')!=[1,2]:raise ValueError('Unrecognised field quality policy.')

def _edges(values):
    values=np.asarray(values,dtype=float)
    if len(values)<2 or not np.all(np.isfinite(values)) or not np.all(np.diff(values)>0):
        raise ValueError('Model grid axes need at least two distinct ascending coordinates.')
    mids=(values[:-1]+values[1:])/2
    return np.r_[values[0]-(mids[0]-values[0]),mids,values[-1]+(values[-1]-mids[-1])]

def _unit_sphere(latitude,longitude):
    lat,lon=np.radians(latitude),np.radians(longitude)
    return np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))

def align_satellite(model,satellite,policy):
    """Return one row per native model cell, including explicit nonmatches."""
    validate_policy(policy)
    m=model.chlorophyll_ug_l.isel(time=0,depth=0).transpose('latitude','longitude')
    lats,lons=m.latitude.values,m.longitude.values
    lat_edges,lon_edges=_edges(lats),_edges(lons)
    ny,nx=len(lats),len(lons)
    yy,xx=np.meshgrid(lats,lons,indexing='ij')
    values=np.asarray(m.values,dtype=float)
    if (values[np.isfinite(values)]<0).any():raise ValueError('Model input must already pass source quality checks.')
    cells=pd.DataFrame({'model_latitude':yy.ravel(),'model_longitude':xx.ravel(),
                        'model_chlorophyll_ug_l':values.ravel()})
    cells['satellite_pixels_total']=0;cells['satellite_pixels_valid']=0
    cells['satellite_valid_fraction']=np.nan;cells['satellite_mean_ug_l']=np.nan
    cells['comparison_status']=np.where(np.isfinite(values.ravel()),'satellite_not_provided','model_missing')
    model_time=np.datetime_as_string(model.time.values[0],unit='s')+'Z'
    summary={'model_valid_time_utc':model_time,'model_depth_m':float(model.depth.values[0]),
             'model_valid_cells':int(np.isfinite(values).sum()),'model_total_cells':int(values.size),
             'satellite_status':'not_provided','satellite_valid_cells':None,'comparable_cells':0,
             'support':'Satellite optical-surface estimates are contextual and are not fixed-depth bottle measurements.'}
    if satellite is None:return cells,summary
    if satellite.time.size!=1:raise ValueError('Exactly one satellite time is required.')
    s=satellite.chlorophyll_ug_l.isel(time=0).transpose('latitude','longitude')
    if len(np.unique(s.latitude.values))!=s.latitude.size or len(np.unique(s.longitude.values))!=s.longitude.size:
        raise ValueError('Duplicate satellite coordinate.')
    slat,slon=np.meshgrid(s.latitude.values,s.longitude.values,indexing='ij')
    sv=np.asarray(s.values,dtype=float)
    if (sv[np.isfinite(sv)]<0).any():raise ValueError('Satellite input must already pass source quality checks.')
    sat_time=np.datetime_as_string(satellite.time.values[0],unit='s')+'Z'
    time_difference=float((satellite.time.values[0]-model.time.values[0])/np.timedelta64(1,'h'))
    summary.update(satellite_valid_time_utc=sat_time,satellite_valid_cells=int(np.isfinite(sv).sum()),satellite_total_cells=int(sv.size),
                   satellite_minus_model_time_hours=time_difference)
    if np.datetime64(model.time.values[0],'D')!=np.datetime64(satellite.time.values[0],'D'):
        cells.loc[np.isfinite(values.ravel()),'comparison_status']='different_utc_day'
        summary['satellite_status']='different_utc_day';return cells,summary
    yi=np.searchsorted(lat_edges,slat.ravel(),side='right')-1
    xi=np.searchsorted(lon_edges,slon.ravel(),side='right')-1
    inside=(yi>=0)&(yi<ny)&(xi>=0)&(xi<nx)
    ids=yi[inside]*nx+xi[inside];flat=sv.ravel()[inside];weights=np.cos(np.radians(slat.ravel()[inside]))
    total=np.bincount(ids,minlength=nx*ny);valid=np.isfinite(flat)
    count=np.bincount(ids[valid],minlength=nx*ny)
    sumw=np.bincount(ids[valid],weights=weights[valid],minlength=nx*ny)
    sumv=np.bincount(ids[valid],weights=flat[valid]*weights[valid],minlength=nx*ny)
    fraction=np.divide(count,total,out=np.full(nx*ny,np.nan),where=total>0)
    mean=np.divide(sumv,sumw,out=np.full(nx*ny,np.nan),where=sumw>0)
    comparable=np.isfinite(values.ravel())&(count>0)&(fraction>=policy['minimum_satellite_valid_fraction'])
    cells['satellite_pixels_total']=total;cells['satellite_pixels_valid']=count;cells['satellite_valid_fraction']=fraction
    cells.loc[comparable,'satellite_mean_ug_l']=mean[comparable]
    cells['comparison_status']=np.where(~np.isfinite(values.ravel()),'model_missing',
                                      np.where(total==0,'no_satellite_footprint',np.where(count==0,'satellite_missing',
                                      np.where(~comparable,'insufficient_satellite_coverage','matched_context_only'))))
    summary.update(satellite_status='matched_context_only' if comparable.any() else 'no_comparable_cells',
                   comparable_cells=int(comparable.sum()),coverage_denominator='Native satellite pixel centres within each model cell and selected study area; includes missing pixels.',
                   aggregation=policy['satellite_aggregation'])
    return cells,summary

def align_field(model,observations,mission,policy,native_quality_screened=False):
    """Audit all rows, preserving nonmatches and rejecting fluorescence as CPHL."""
    validate_policy(policy)
    if model.time.size!=1 or np.datetime64(model.time.values[0],'D')!=np.datetime64(mission.window.start.replace(tzinfo=None),'D'):
        raise ValueError('Model date does not match the saved mission.')
    df=observations.copy().reset_index(drop=True)
    aliases={'parameter':'variable','platformId':'platform_id','valueQc':'value_qc'}
    for old,new in aliases.items():
        if old in df and new not in df:df[new]=df[old]
    required={'variable','time','latitude','longitude','depth','value','value_qc'}
    if not required.issubset(df):raise ValueError('Field data lacks required columns: '+', '.join(sorted(required-set(df))))
    n=len(df);times=pd.to_datetime(df.time,utc=True,errors='coerce',format='mixed')
    time_zone_explicit=df.time.astype(str).str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$',case=False,regex=True).to_numpy()
    lat=pd.to_numeric(df.latitude,errors='coerce').to_numpy(dtype=float);lon=pd.to_numeric(df.longitude,errors='coerce').to_numpy(dtype=float)
    depth=pd.to_numeric(df.depth,errors='coerce').to_numpy(dtype=float);qc=pd.to_numeric(df.value_qc,errors='coerce').to_numpy(dtype=float)
    raw=pd.to_numeric(df.value,errors='coerce').to_numpy(dtype=float)
    m=model.chlorophyll_ug_l.isel(time=0,depth=0).transpose('latitude','longitude');yy,xx=np.meshgrid(m.latitude.values,m.longitude.values,indexing='ij')
    mv=np.asarray(m.values).ravel();valid_model=np.isfinite(mv)
    if not valid_model.any():raise ValueError('No usable model cells to compare.')
    gy,gx=yy.ravel()[valid_model],xx.ravel()[valid_model];gv=mv[valid_model]
    position=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=180)
    distance=np.full(n,np.nan);nearest_y=np.full(n,np.nan);nearest_x=np.full(n,np.nan);model_value=np.full(n,np.nan)
    if position.any():
        tree=cKDTree(_unit_sphere(gy,gx));chord,idx=tree.query(_unit_sphere(lat[position],lon[position]))
        distance[position]=2*6371000*np.arcsin(np.clip(chord/2,0,1));nearest_y[position]=gy[idx];nearest_x[position]=gx[idx];model_value[position]=gv[idx]
    day=mission.window.start
    same_day=(times.notna()&(times>=day)&(times<mission.window.end_exclusive)).to_numpy()
    region=position&(lat>=mission.region.south)&(lat<=mission.region.north)&(lon>=mission.region.west)&(lon<=mission.region.east)
    field_is_cphl=df.variable.astype(str).str.upper().eq('CPHL').to_numpy()
    # Only a previously screened/normalised CPHL record is eligible to compare.
    screened=('chlorophyll_ug_l' in df and 'exclusion_flags' in df)
    normal=pd.to_numeric(df['chlorophyll_ug_l'],errors='coerce').to_numpy(dtype=float) if screened else np.full(n,np.nan)
    screened_ok=(pd.to_numeric(df['exclusion_flags'],errors='coerce').fillna(65535).to_numpy()==0)&np.isfinite(normal)&(normal>=0) if screened else np.zeros(n,dtype=bool)
    rules={'wrong_variable':~field_is_cphl,'value_qc_not_accepted':~np.isin(qc,policy['accepted_value_qc']),
           'invalid_value':~np.isfinite(raw)|(raw<0),'different_or_invalid_utc_day':~same_day,'time_zone_not_explicit':~time_zone_explicit,
           'outside_area_or_invalid_position':~region,'model_cell_too_far_or_missing':~np.isfinite(distance)|(distance>policy['maximum_field_distance_m']),
           'depth_mismatch_or_missing':~np.isfinite(depth)|(depth<mission.depth.minimum_m)|(depth>mission.depth.maximum_m)|(abs(depth-float(model.depth.values[0]))>policy['maximum_field_depth_difference_m']),
           'source_qc_and_units_not_verified':~screened_ok}
    reasons=[];matched=[]
    for i in range(n):
        failed=[name for name,mask in rules.items() if mask[i]]
        reasons.append(';'.join(failed));matched.append(not failed)
    if 'source_row' not in df:df['source_row']=np.arange(n)
    df['time_utc']=times.dt.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
    df['nearest_model_latitude']=nearest_y;df['nearest_model_longitude']=nearest_x;df['distance_to_model_m']=distance
    df['model_valid_time_utc']=mission.window.start.isoformat();df['time_difference_hours']=(times-day).dt.total_seconds()/3600
    df['comparison_status']=np.where(matched,'matched_provisional','not_compared');df['not_compared_reasons']=reasons
    df['matched_model_chlorophyll_ug_l']=np.where(matched,model_value,np.nan)
    df['matched_field_chlorophyll_ug_l']=np.where(matched,normal,np.nan)
    summary={'total_records':n,'matched_provisional':int(np.sum(matched)),'not_compared':int(n-np.sum(matched)),
             'CPHL_records':int(field_is_cphl.sum()),'fluorescence_records':int(df.variable.astype(str).str.upper().eq('FLU2').sum()),
             'records_inside_area':int(region.sum()),'records_same_utc_day':int(same_day.sum()),
             'time_range_utc':[times.min().isoformat(),times.max().isoformat()] if times.notna().any() else None,
             'reason_counts_nonexclusive':{name:int(mask.sum()) for name,mask in rules.items()},
             'independent_evaluation_ready':False,
             'limitations':'Instantaneous observations versus a daily mean have different support; native time/position/depth quality and independence require review.'}
    if native_quality_screened:
        if not {'timeQc','positionQc','depthQc','source_file'}.issubset(df.columns):raise ValueError('Native field quality columns are missing.')
        summary['native_quality_screened']=True
        summary['location_basis']='per-observation precise coordinates in original station files'
        summary['limitations']='Native time, position, depth and value QC were screened. Instantaneous observations and a daily model mean have different support; planner performance is not established.'
    return df,summary
