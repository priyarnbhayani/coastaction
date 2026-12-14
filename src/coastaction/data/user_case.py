"""Build a verified local case from files supplied by the user."""
from pathlib import Path
import json
import xarray as xr
from coastaction.data.import_model import import_model
from coastaction.evidence.case import run_alignment
from coastaction.evidence.candidate_case import build_candidate_case
from coastaction.evaluation.freeze import freeze


def portal_field_inventory(inventory,field_path):
    """Recognise supported portal CSVs without guessing missing version/part."""
    headers={}
    with field_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("#"):break
            key,sep,value=line[1:].strip().partition(":")
            if sep:headers[key.strip()]=value.strip()
    product,dataset=headers.get("Product"),headers.get("Dataset")
    if not product and not dataset:return inventory,None
    allowed={
        ("INSITU_GLO_BGC_DISCRETE_MY_013_046","cmems_obs-ins_glo_bgc-chl_my_na_irr"),
        ("INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032","cmems_obs-ins_bal_phybgcwav_mynrt_na_irr"),
    }
    if (product,dataset) not in allowed:
        raise ValueError("The portal field product is not supported for chlorophyll comparisons.")
    result=dict(inventory);result["sources"]=[dict(s) for s in inventory["sources"]]
    source=next(s for s in result["sources"] if s["role"]=="field_observations")
    source.update(product_id=product,dataset_id=dataset,version="not_embedded_in_portal_csv",
                  part="not_embedded_in_portal_csv",variable="CPHL",units="mg m-3",
                  standard_name="mass_concentration_of_chlorophyll_a_in_sea_water",
                  access_route="Copernicus Marine portal CSV; dataset version and part not embedded",
                  native_time_position_depth_qc="not available in portal CSV")
    return result,"portal_cphl_provisional_v1"


def import_user_case(root: Path,model_path: Path,mission,satellite_path: Path|None=None,field_path: Path|None=None):
    inventory=json.loads((root/"config/sources.json").read_text())
    field_screening=None
    if field_path is not None:inventory,field_screening=portal_field_inventory(inventory,field_path)
    for path,role in ((model_path,"primary_model"),(satellite_path,"satellite_context")):
        if path is None:continue
        source=next(s for s in inventory["sources"] if s["role"]==role)
        with xr.open_dataset(path) as dataset:
            product=dataset.attrs.get("subset:productId")
            dataset_id=dataset.attrs.get("subset:datasetId")
            expected=source["dataset_id"]+"_"+source["version"]
            if product!=source["product_id"] or dataset_id!=expected:
                raise ValueError(f"{role} file is missing the expected Copernicus product and dataset-version metadata.")
    case=import_model(root,model_path,mission,inventory)
    alignment=run_alignment(root,case,satellite_path,field_path,field_screening=field_screening,
                            preserve_satellite_original=bool(satellite_path and satellite_path.stat().st_size<=50*1024*1024))
    candidate=build_candidate_case(root,case,alignment)
    evaluation=freeze(root,case,candidate)
    return {"case":case,"alignment":alignment,"candidate":candidate,"evaluation":evaluation}
