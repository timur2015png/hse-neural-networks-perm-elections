"""Read-only audit of saved NeuroSimulator XML projects. No network fitting."""
from pathlib import Path
import json, hashlib
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
def audit(root=ROOT):
    output=[]
    for p in sorted((root/'models').glob('*.np4')):
        r=ET.fromstring(p.read_bytes())
        n=r.find('NetStruct');inp=n.find("Layer[@Name='Input']");out=n.find("Layer[@Name='Output']")
        hidden=n.find('HiddenLayers').findall('Layer')
        graphs={s.get('Id'):s.findall('Point')[-1].attrib for s in r.find('ErrorGraphData') if s.findall('Point')}
        output.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                           architecture=[int(inp.get('Size'))]+[int(x.get('Size')) for x in hidden]+[int(out.get('Size'))],
                           output_activation=out.find('ActivationFunction').get('Type'),
                           iterations=int(r.find('TrainStatus').get('TotalIterations')),
                           final_errors={k:float(v['Y']) for k,v in graphs.items()}))
    return output
if __name__=='__main__':
    records=audit();dest=ROOT/'results'/'saved_models_audit.json'
    dest.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(records,ensure_ascii=False,indent=2))
