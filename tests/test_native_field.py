from pathlib import Path
import zipfile
import numpy as np
import pytest
import xarray as xr
from coastaction.evidence.native_field import screen_native_field

SOURCE={'product_id':'INSITU_GLO_BGC_DISCRETE_MY_013_046','dataset_id':'cmems_obs-ins_glo_bgc-chl_my_na_irr',
        'version':'202411','part':'history','variable':'CPHL','units':'mg m-3',
        'standard_name':'mass_concentration_of_chlorophyll_a_in_sea_water'}

def bundle(tmp_path, position_qc=(1,1)):
    ds=xr.Dataset({
        'TIME_QC':('TIME',[1,1]),'POSITION_QC':('TIME',list(position_qc)),
        'PRECISE_LATITUDE':('TIME',[58.34,58.30]),'PRECISE_LONGITUDE':('TIME',[11.02,10.84]),
        'LATITUDE':xr.DataArray(58.26),'LONGITUDE':xr.DataArray(11.43),
        'DEPH':(('TIME','DEPTH'),[[0.],[0.]],{'positive':'down','units':'m'}),
        'DEPH_QC':(('TIME','DEPTH'),[[1],[1]]),
        'CPHL':(('TIME','DEPTH'),[[2.1],[1.7]],{'standard_name':SOURCE['standard_name'],'units':'mg m-3'}),
        'CPHL_QC':(('TIME','DEPTH'),[[1],[1]])},
        coords={'TIME':np.array(['2023-08-10T13:30','2023-08-10T16:15:00.500'],dtype='datetime64[ns]')},
        attrs={'platform_code':'EXAMPLE','institution':'Example','data_mode':'R'})
    nc=tmp_path/'station.nc';ds.to_netcdf(nc,engine='h5netcdf')
    out=tmp_path/'source.zip'
    with zipfile.ZipFile(out,'w') as z:z.write(nc,nc.name)
    return out

def test_native_qc_uses_measurement_positions_and_rejects_bad_flags(tmp_path):
    source=bundle(tmp_path,(1,4));before=source.read_bytes()
    rows,report=screen_native_field(source,SOURCE)
    assert rows.latitude.tolist()==[58.34,58.30]
    assert rows.longitude.tolist()==[11.02,10.84]
    assert rows.exclusion_flags.tolist()==[0,64]
    assert rows.chlorophyll_ug_l.iloc[0]==pytest.approx(2.1)
    assert np.isnan(rows.chlorophyll_ug_l.iloc[1])
    assert report['screened_records']==1 and source.read_bytes()==before

def test_native_qc_rejects_unsafe_archive_members(tmp_path):
    source=tmp_path/'source.zip'
    with zipfile.ZipFile(source,'w') as z:z.writestr('../escape.nc','irrelevant')
    with pytest.raises(ValueError,match='top-level'):
        screen_native_field(source,SOURCE)
