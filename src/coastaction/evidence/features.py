"""Auditable native-model candidate cells and incremental coverage features."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

def site_id(latitude,longitude,version):
    lat=int(round(float(latitude)*1_000_000));lon=int(round(float(longitude)*1_000_000))
    return f"M-{version}-{'N' if lat>=0 else 'S'}{abs(lat):08d}-{'E' if lon>=0 else 'W'}{abs(lon):09d}"

def distances_m(latitudes,longitudes):
    lat=np.radians(np.asarray(latitudes,dtype=float));lon=np.radians(np.asarray(longitudes,dtype=float))
    xyz=np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))
    return 2*6371000*np.arcsin(np.clip(cdist(xyz,xyz)/2,0,1))

def _validate_features(config):
    if config.get('coverage_definition')!='fraction_of_model_valid_cell_centres_within_radius':raise ValueError('Unknown coverage definition.')
    if config.get('comparison')!='within_area_percentile_not_reference_period_anomaly':raise ValueError('Unknown comparison definition.')
    radius=config.get('coverage_radius_m',0)
    if not isinstance(radius,(int,float)) or not np.isfinite(radius) or radius<=0:raise ValueError('Coverage radius must be positive and finite.')
    if config.get('quantile_method')!='linear' or config.get('percentile_rank')!='fraction_of_valid_area_values_less_than_or_equal':raise ValueError('Unknown quantile policy.')

def incremental_coverage(candidates,selected_ids,radius_m):
    """Coverage of the currently uncovered, model-valid grid-cell centres.

    Selected IDs are accounted for regardless of whether they were required or
    completed. An unresolved ID is rejected rather than silently ignored.
    """
    if not np.isfinite(radius_m) or radius_m<=0:raise ValueError('Coverage radius must be positive and finite.')
    water=candidates.loc[candidates.model_valid].copy().reset_index(drop=True)
    if water.site_id.duplicated().any():raise ValueError('Duplicate site ID.')
    ids={s:i for i,s in enumerate(water.site_id)}
    if len(selected_ids)!=len(set(selected_ids)):raise ValueError('Selected site IDs must be unique.')
    if any(s not in ids for s in selected_ids):raise ValueError('A selected site ID is not a valid model cell.')
    if water.empty:return pd.DataFrame(columns=['site_id','incremental_coverage_cells','incremental_coverage_fraction'])
    d=distances_m(water.latitude,water.longitude);covered=np.zeros(len(water),dtype=bool)
    for selected in selected_ids:covered|=d[ids[selected]]<=radius_m
    target=(d<=radius_m)&~covered[None,:]
    counts=target.sum(axis=1)
    result=pd.DataFrame({'site_id':water.site_id,'incremental_coverage_cells':counts.astype(int),
                         'incremental_coverage_fraction':counts/len(water)})
    return result

def build_features(model,mission,source,config,alignment=None,field_audit=None,source_context=None):
    _validate_features(config)
    if model.time.size!=1 or model.depth.size!=1:raise ValueError('Exactly one model day and depth are required.')
    if np.datetime64(model.time.values[0],'D')!=np.datetime64(mission.window.start.replace(tzinfo=None),'D'):
        raise ValueError('Model date differs from mission date.')
    arr=model.chlorophyll_ug_l.isel(time=0,depth=0).transpose('latitude','longitude')
    flags=model.exclusion_flags.isel(time=0,depth=0).transpose('latitude','longitude').values
    values=np.asarray(arr.values,dtype=float);lats=np.asarray(arr.latitude.values,dtype=float);lons=np.asarray(arr.longitude.values,dtype=float)
    if len(np.unique(lats))!=len(lats) or len(np.unique(lons))!=len(lons):raise ValueError('Duplicate model grid coordinates.')
    yy,xx=np.meshgrid(lats,lons,indexing='ij');within=(yy>=mission.region.south)&(yy<=mission.region.north)&(xx>=mission.region.west)&(xx<=mission.region.east)
    valid=np.isfinite(values)&(values>=0)&(flags==0)&within
    if not valid.any():raise ValueError('No valid model water cells are available in the area.')
    depth=float(model.depth.values[0]);depth_ok=mission.depth.minimum_m<=depth<=mission.depth.maximum_m
    ref=np.sort(values[valid]);threshold=float(np.quantile(ref,mission.comparison.percentile/100,method=config['quantile_method']))
    f=values.ravel();water=valid.ravel();inside=within.ravel();raw_flags=np.asarray(flags).ravel();site_ids=[site_id(y,x,source['version']) for y,x in zip(yy.ravel(),xx.ravel())]
    if len(site_ids)!=len(set(site_ids)):raise ValueError('Site coordinates collide at declared ID precision.')
    def native_id(latitude, longitude):
        # Alignment CSVs may round original float32 coordinates. Resolve them
        # to the unique native grid centre rather than deriving a different ID.
        ys=np.flatnonzero(np.abs(lats-float(latitude))<=.000005)
        xs=np.flatnonzero(np.abs(lons-float(longitude))<=.000005)
        if len(ys)!=1 or len(xs)!=1:raise ValueError('Alignment coordinates do not uniquely match the native model grid.')
        return site_id(lats[ys[0]],lons[xs[0]],source['version'])
    rank=np.full(len(f),np.nan);rank[water]=100*np.searchsorted(ref,f[water],side='right')/len(ref)
    excluded=set(mission.constraints.excluded_site_ids);required=set(mission.constraints.required_site_ids);completed=set(mission.constraints.completed_site_ids)
    valid_ids={sid for sid,ok in zip(site_ids,water) if ok}
    unknown={'required':sorted(required-valid_ids),'excluded':sorted(excluded-set(site_ids)),'completed':sorted(completed-valid_ids)}
    df=pd.DataFrame({'site_id':site_ids,'latitude':yy.ravel(),'longitude':xx.ravel(),
                     'study_grid_row':np.repeat(np.arange(len(lats)),len(lons)),'study_grid_column':np.tile(np.arange(len(lons)),len(lats)),
                     'inside_study_area':inside,'model_valid':water,'model_exclusion_flags':raw_flags,
                     'model_depth_m':depth,'depth_allowed':depth_ok,'chlorophyll_ug_l':np.where(water,f,np.nan),
                     'comparison_threshold_ug_l':threshold,'within_area_percentile_rank':rank,
                     'elevated':pd.array(np.where(water,f>threshold,None),dtype='boolean'),
                     'required':[x in required for x in site_ids],'excluded':[x in excluded for x in site_ids],
                     'completed':[x in completed for x in site_ids]})
    df['eligible_model_screen']=df.model_valid & df.inside_study_area & df.depth_allowed & ~df.excluded & ~df.completed
    def reason(row):
        values=[]
        if not row.inside_study_area:values.append('outside_study_area')
        if not row.model_valid:values.append('missing_or_invalid_model_water_cell')
        if not row.depth_allowed:values.append('depth_not_allowed')
        if row.excluded:values.append('excluded_by_mission')
        if row.completed:values.append('already_completed')
        return ';'.join(values) or 'passes_model_screen_access_unverified'
    df['eligibility_reason']=[reason(row) for row in df.itertuples()]
    df['access_status']='not_verified'
    # Excluded cells stay in the spatial-characterisation target. An excluded
    # site cannot be chosen, but its neighbourhood may still need coverage.
    initial=incremental_coverage(df,[],config['coverage_radius_m'])
    df=df.merge(initial,on='site_id',how='left',validate='one_to_one')
    df['satellite_comparison_status']='not_available';df['satellite_chlorophyll_ug_l']=np.nan
    for col in ('satellite_pixels_total','satellite_pixels_valid','satellite_valid_fraction'):df[col]=np.nan
    if alignment is not None:
        if not {'model_latitude','model_longitude','comparison_status','satellite_mean_ug_l'}.issubset(alignment):raise ValueError('Alignment data is incomplete.')
        a=alignment.copy();a['site_id']=[native_id(y,x) for y,x in zip(a.model_latitude,a.model_longitude)]
        if a.site_id.duplicated().any():raise ValueError('Duplicate alignment model cell.')
        if set(a.site_id)!=set(df.site_id):raise ValueError('Alignment cells do not match the model grid.')
        if a.loc[a.comparison_status!='matched_context_only','satellite_mean_ug_l'].notna().any():
            raise ValueError('An unmatched satellite value cannot be used as comparable evidence.')
        if a.loc[a.comparison_status=='matched_context_only','satellite_mean_ug_l'].isna().any():
            raise ValueError('Matched satellite evidence is missing its value.')
        extra=['satellite_pixels_total','satellite_pixels_valid','satellite_valid_fraction']
        for col in extra:
            if col not in a:a[col]=np.nan
        a=a[['site_id','comparison_status','satellite_mean_ug_l']+extra]
        df=df.drop(columns=['satellite_comparison_status','satellite_chlorophyll_ug_l']+extra).merge(a,on='site_id',validate='one_to_one').rename(columns={'comparison_status':'satellite_comparison_status','satellite_mean_ug_l':'satellite_chlorophyll_ug_l'})
    matched={}
    if field_audit is not None and len(field_audit):
        selected=field_audit.loc[field_audit.comparison_status=='matched_provisional']
        for row in selected.itertuples():
            sid=native_id(row.nearest_model_latitude,row.nearest_model_longitude)
            matched.setdefault(sid,[]).append({'source_row':int(row.source_row),'time_utc':row.time_utc,
                'distance_m':float(row.distance_to_model_m),'value_ug_l':float(row.matched_field_chlorophyll_ug_l),
                'sample_depth_m':float(row.depth),'value_qc':str(row.value_qc)})
    df['matched_field_count']=[len(matched.get(s,[])) for s in df.site_id]
    df['model_valid_time_utc']=mission.window.start.isoformat();df['model_source_dataset']=source['dataset_id'];df['model_source_version']=source['version']
    df['quality_status']=np.where(df.model_valid,'model_qc_passed_independent_validation_not_established','model_missing_or_rejected')
    # Site evidence is assembled from these same rows; never copy a value from
    # an unmatched satellite or fluorescence observation into chlorophyll.
    context=source_context or {}
    sat_context=context.get('satellite',{})
    sat_comparison=context.get('satellite_comparison',{})
    evidence=[]
    for row in df.to_dict(orient='records'):
        sid=row['site_id']
        evidence.append({'site_id':sid,'location':{'latitude':float(row['latitude']),'longitude':float(row['longitude']),'crs':'EPSG:4326'},
            'model_source':{'dataset_id':source['dataset_id'],'version':source['version'],
            'valid_time_utc':mission.window.start.isoformat(),'forecast_issue_time':context.get('model',{}).get('forecast_issue_time'),
            'original_sha256':context.get('model',{}).get('original_sha256'),'depth_m':depth,'units':'ug/L',
            'chlorophyll':float(row['chlorophyll_ug_l']) if row['model_valid'] else None,
            'exclusion_flags':int(row['model_exclusion_flags'])},
            'comparison':{'type':'within_area_percentile','reference':'all_valid_native_model_water_cells_before_site_exclusions',
                          'percentile':float(mission.comparison.percentile),'threshold_ug_l':threshold,'operator':'strictly_greater',
                          'rank':float(row['within_area_percentile_rank']) if row['model_valid'] else None,
                          'elevated':bool(row['elevated']) if row['model_valid'] else None,'reference_period_anomaly':None},
            'satellite':{'status':row['satellite_comparison_status'],'valid_time_utc':sat_context.get('valid_time_utc'),
                         'time_difference_from_model_hours':sat_comparison.get('satellite_minus_model_time_hours'),
                         'depth_support':sat_context.get('depth_support'),'units':'ug/L',
                         'pixels_total':None if pd.isna(row['satellite_pixels_total']) else int(row['satellite_pixels_total']),
                         'pixels_valid':None if pd.isna(row['satellite_pixels_valid']) else int(row['satellite_pixels_valid']),
                         'valid_fraction':None if pd.isna(row['satellite_valid_fraction']) else float(row['satellite_valid_fraction']),
                         'chlorophyll_ug_l':None if pd.isna(row['satellite_chlorophyll_ug_l']) else float(row['satellite_chlorophyll_ug_l'])},
            'field':{'matched_records':matched.get(sid,[]),'independent_validation':'not_established'},
            'quality_status':row['quality_status'],
            'eligibility':{'passes_model_screen':bool(row['eligible_model_screen']),'reason':row['eligibility_reason'],
                           'required':bool(row['required']),'excluded':bool(row['excluded']),'completed':bool(row['completed']),'access':'not_verified'},
            'initial_geographic_coverage':{'radius_m':config['coverage_radius_m'],'model_valid_cells':None if pd.isna(row['incremental_coverage_cells']) else int(row['incremental_coverage_cells']),
                                           'fraction_of_all_valid_model_cells':None if pd.isna(row['incremental_coverage_fraction']) else float(row['incremental_coverage_fraction'])}})
    summary={'total_cells':len(df),'model_valid_cells':int(water.sum()),'eligible_model_cells':int(df.eligible_model_screen.sum()),
             'threshold_ug_l':threshold,'reference_count':int(len(ref)),'elevated_model_cells':int((f[water]>threshold).sum()),
             'required_sites':sorted(required),'excluded_sites':sorted(excluded),'completed_sites':sorted(completed),
             'unresolved_site_ids':unknown,'site_ids_resolved_and_depth_allowed':not any(unknown.values()) and depth_ok,
             'coverage_radius_m':config['coverage_radius_m'],'coverage_target':'all valid model-cell centres; not navigation access or route feasibility',
             'access_status':'not_verified','independent_validation':False}
    return df,evidence,summary
