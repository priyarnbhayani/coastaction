"""Read original Copernicus station files using per-observation coordinates and QC."""
from io import BytesIO
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import xarray as xr
from coastaction.exports.records import digest
from coastaction.quality.standardise import unit_factor


def screen_native_field(bundle: Path, source: dict):
    """Preserve native QC and reject missing/invalid observations conservatively.

    The input is a ZIP of original station NetCDF files, not an exported subset.
    Use PRECISE_* coordinates for each measurement, never the fixed station
    coordinate, which can be far from a particular cruise position.
    """
    if source['variable'] != 'CPHL' or source['standard_name'] != 'mass_concentration_of_chlorophyll_a_in_sea_water':
        raise ValueError('Only declared chlorophyll-a observations are supported.')
    if bundle.stat().st_size > 50 * 1024 * 1024:
        raise ValueError('Field archive exceeds 50 MB.')
    factor = unit_factor(source['units'])
    rows=[]; files=[]
    with zipfile.ZipFile(bundle) as archive:
        members=sorted(archive.infolist(),key=lambda x:x.filename)
        if not members or len(members)>100:
            raise ValueError('The field archive must contain 1–100 station files.')
        if len({m.filename for m in members})!=len(members):
            raise ValueError('Duplicate archive filename.')
        if sum(m.file_size for m in members)>100*1024*1024:
            raise ValueError('Field archive is too large when expanded.')
        for member in members:
            if Path(member.filename).name!=member.filename or not member.filename.endswith('.nc'):
                raise ValueError('The field archive must contain only top-level NetCDF files.')
            with xr.open_dataset(BytesIO(archive.read(member)),engine='h5netcdf') as ds:
                required={'TIME','TIME_QC','PRECISE_LATITUDE','PRECISE_LONGITUDE','POSITION_QC','DEPH','DEPH_QC','CPHL','CPHL_QC'}
                if not required.issubset(ds.variables):
                    raise ValueError('Native station file is missing observation coordinates or QC.')
                if ds.CPHL.dims!=('TIME','DEPTH') or ds.DEPH.dims!=('TIME','DEPTH'):
                    raise ValueError('Unsupported native observation dimensions.')
                if ds.CPHL.attrs.get('standard_name')!=source['standard_name'] or unit_factor(ds.CPHL.attrs.get('units',''))!=factor:
                    raise ValueError('Native chlorophyll units or identity do not match the source inventory.')
                if ds.DEPH.attrs.get('positive')!='down' or ds.DEPH.attrs.get('units')!='m':
                    raise ValueError('Native depth must be metres positive down.')
                platform=str(ds.attrs.get('platform_code','')).strip()
                if not platform: raise ValueError('Native station file lacks a platform identifier.')
                files.append({'filename':member.filename,'platform_id':platform,'institution':str(ds.attrs.get('institution','')),
                              'data_mode':str(ds.attrs.get('data_mode','')),'date_modified':str(ds.attrs.get('date_modified',''))})
                for ti in range(ds.sizes['TIME']):
                    timestamp=pd.Timestamp(ds.TIME.values[ti])
                    stamp=timestamp.isoformat()+'Z' if not pd.isna(timestamp) else ''
                    for di in range(ds.sizes['DEPTH']):
                        val=float(ds.CPHL.values[ti,di]);depth=float(ds.DEPH.values[ti,di])
                        # Empty slots in a profile are not observations.
                        if not np.isfinite(val) and not np.isfinite(depth): continue
                        rows.append({'source_file':member.filename,'parameter':'CPHL','platformId':platform,
                            'time':stamp,'latitude':float(ds.PRECISE_LATITUDE.values[ti]),
                            'longitude':float(ds.PRECISE_LONGITUDE.values[ti]),'depth':depth,'value':val,
                            'valueQc':float(ds.CPHL_QC.values[ti,di]),'timeQc':float(ds.TIME_QC.values[ti]),
                            'positionQc':float(ds.POSITION_QC.values[ti]),'depthQc':float(ds.DEPH_QC.values[ti,di])})
    if not rows: raise ValueError('The native station files contain no observations.')
    df=pd.DataFrame(rows);flags=np.zeros(len(df),dtype=np.uint16)
    number=lambda n:pd.to_numeric(df[n],errors='coerce').to_numpy(dtype=float)
    value,lat,lon,depth=(number(n) for n in ('value','latitude','longitude','depth'))
    flags[~np.isfinite(value)|(value<0)]|=1
    flags[~np.isin(number('valueQc'),[1,2])]|=2
    flags[~np.isfinite(lat)|~np.isfinite(lon)|(abs(lat)>90)|(abs(lon)>180)]|=4
    flags[~np.isfinite(depth)|(depth<0)]|=8
    flags[pd.to_datetime(df.time,utc=True,errors='coerce',format='mixed').isna().to_numpy()]|=16
    flags[~np.isin(number('timeQc'),[1,2])]|=32
    flags[~np.isin(number('positionQc'),[1,2])]|=64
    flags[~np.isin(number('depthQc'),[1,2])]|=128
    keys=['platformId','time','latitude','longitude','depth']
    flags[df.duplicated(keys,keep=False).to_numpy()]|=256
    df.insert(0,'source_row',np.arange(len(df)))
    df['chlorophyll_ug_l']=np.where(flags==0,value*factor,np.nan)
    df['exclusion_flags']=flags
    report={'screening_mode':'native_insitu_v1','raw_sha256':digest(bundle),'product_id':source['product_id'],
        'dataset_id':source['dataset_id'],'dataset_version':source['version'],'dataset_part':source['part'],
        'variable':'CPHL','units':source['units'],'unit_factor_to_ug_l':factor,'coordinate_basis':'PRECISE_LATITUDE and PRECISE_LONGITUDE per observation',
        'accepted_qc':[1,2],'files':files,'total_records':len(df),'screened_records':int((flags==0).sum()),
        'exclusion_counts_nonexclusive':{str(bit):int(np.count_nonzero(flags&bit)) for bit in (1,2,4,8,16,32,64,128,256)},
        'flag_meanings':{'1':'invalid_value','2':'value_qc_not_accepted','4':'invalid_position','8':'invalid_depth',
          '16':'invalid_time','32':'time_qc_not_accepted','64':'position_qc_not_accepted','128':'depth_qc_not_accepted','256':'duplicate_or_conflicting_record'},
        'native_time_position_depth_qc':'screened with accepted flags 1 and 2',
        'independent_validation_ready':False,
        'limitation':'Instantaneous field samples and daily model means have different support; performance is not independently established.'}
    return df,report
