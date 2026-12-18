import argparse, pathlib, tempfile, subprocess, sys, json, gzip, hashlib, shutil
from verify import verify,digest,root
p=argparse.ArgumentParser();p.add_argument('base',type=pathlib.Path);p.add_argument('--s0',action='store_true');p.add_argument('--ax6p',action='store_true');p.add_argument('--ax6q',action='store_true');p.add_argument('--ax7a',action='store_true');p.add_argument('--ax7b',action='store_true');p.add_argument('--ax7c',action='store_true');p.add_argument('--ax7d',action='store_true');p.add_argument('--ax7e',action='store_true');p.add_argument('--ax7v',action='store_true');p.add_argument('--ax7w',action='store_true');p.add_argument('--ax7f',action='store_true');p.add_argument('--ax7x',action='store_true');p.add_argument('--ax7y',action='store_true');p.add_argument('--ax7z',action='store_true');p.add_argument('--ax8a',action='store_true');p.add_argument('--ax8b',action='store_true');p.add_argument('--ax8c',action='store_true');p.add_argument('--ax8d',action='store_true');p.add_argument('--ax8e',action='store_true');p.add_argument('--ax8f',action='store_true');p.add_argument('--ax8g',action='store_true');p.add_argument('--ax8h',action='store_true');p.add_argument('--ax8i',action='store_true');p.add_argument('--ax8j',action='store_true');p.add_argument('--ax6o',action='store_true');p.add_argument('--ax6n',action='store_true');p.add_argument('--ax6m',action='store_true');p.add_argument('--ax6l',action='store_true');p.add_argument('--ax6k',action='store_true');p.add_argument('--ax6j',action='store_true');p.add_argument('--ax6i',action='store_true');p.add_argument('--ax6h',action='store_true');p.add_argument('--ax6g',action='store_true');p.add_argument('--ax6f',action='store_true');p.add_argument('--ax6e',action='store_true');p.add_argument('--ax6d',action='store_true');p.add_argument('--ax6c',action='store_true');p.add_argument('--ax6b',action='store_true');p.add_argument('--ax6a',action='store_true');p.add_argument('--ax5d',action='store_true');p.add_argument('--ax5c',action='store_true');p.add_argument('--ax5b',action='store_true');p.add_argument('--ax5a',action='store_true');p.add_argument('--ax4f',action='store_true');p.add_argument('--ax4e',action='store_true');p.add_argument('--ax4d',action='store_true');p.add_argument('--ax4c',action='store_true');p.add_argument('--ax4b',action='store_true');p.add_argument('--ax4a',action='store_true');p.add_argument('--ax3f',action='store_true');p.add_argument('--ax3e',action='store_true');p.add_argument('--ax3d',action='store_true');p.add_argument('--ax3c',action='store_true');p.add_argument('--ax3b',action='store_true');p.add_argument('--ax3a',action='store_true');p.add_argument('--ax2c',action='store_true');p.add_argument('--ax2b',action='store_true');p.add_argument('--ax2',action='store_true');p.add_argument('--ax1b',action='store_true');p.add_argument('--ax1',action='store_true');p.add_argument('--r6',action='store_true');p.add_argument('--r5',action='store_true');p.add_argument('--r4j',action='store_true');p.add_argument('--r4i',action='store_true');p.add_argument('--r4h',action='store_true');p.add_argument('--r4g',action='store_true');p.add_argument('--r4f',action='store_true');p.add_argument('--r4e',action='store_true');p.add_argument('--r4d',action='store_true');p.add_argument('--r4c',action='store_true');p.add_argument('--r4b',action='store_true');p.add_argument('--r4',action='store_true');p.add_argument('--r2b',action='store_true');p.add_argument('--r3',action='store_true');p.add_argument('--r3b',action='store_true');p.add_argument('--p2a',action='store_true');p.add_argument('--keep-p2a',type=pathlib.Path);a=p.parse_args();base=a.base.resolve();verify(base)
spec=json.loads((root/'REPLAY_SPEC.json').read_text())
if a.keep_p2a and (not a.p2a or a.keep_p2a.exists()):p.error('--keep-p2a requires --p2a and a nonexistent destination')
def run(*args):subprocess.run([sys.executable,*map(str,args)],check=True,stdout=subprocess.DEVNULL)
def compare(path,expected):
 if digest(path)!=expected:raise ValueError('Replay mismatch: '+str(path))
with tempfile.TemporaryDirectory() as t:
 t=pathlib.Path(t);r1=t/'r1';r2=t/'r2'
 run(root/'PlayOptix_R1/build.py',base,r1);run(root/'PlayOptix_R2/build.py',r1,r2)
 for name,out in [('PlayOptix_R1',r1),('PlayOptix_R2',r2)]:
  for f,h in spec['replay_expected'][name].items():compare(out/f,h)
 print('PASS: R1/R2A six outputs exact')
 if a.r2b:
  r2b=t/'r2b';run(root/'PlayOptix_R2B/build.py',base,r1,r2,r2b)
  for f,h in spec['replay_expected']['PlayOptix_R2B'].items():compare(r2b/f,h)
  print('PASS: R2B two outputs exact')
 if a.r3 or a.r3b:
  r3=t/'r3';run(root/'PlayOptix_R3/build.py',base,r1,r3)
  for f,h in spec['replay_expected']['PlayOptix_R3'].items():compare(r3/f,h)
  print('PASS: R3 four outputs exact')
 if a.r3b:
  r3b=t/'r3b';run(root/'PlayOptix_R3B/build.py',base,r3,r3b)
  for f,h in spec['replay_expected']['PlayOptix_R3B'].items():compare(r3b/f,h)
  print('PASS: R3B four outputs exact')
 if a.p2a:
  out=t/'p2a';run(root/'P2A/reconstruct.py',base,'--out',out)
  for f,s in spec['p2a_expected'].items():
   if s['decompressed']:
    h=hashlib.sha256()
    with gzip.open(out/f,'rb') as inp:
     for b in iter(lambda:inp.read(1048576),b''):h.update(b)
    if h.hexdigest()!=s['sha256']:raise ValueError('Decompressed replay mismatch: '+f)
   else:compare(out/f,s['sha256'])
  print('PASS: P2A four outputs exact (tracking decompressed)')
  if a.keep_p2a:shutil.copytree(out,a.keep_p2a)

 if a.r4:
  out=t/"r4";run(root/"PlayOptix_R4/build.py",root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4"].items():compare(out/f,h)
  print("PASS: R4A two outputs exact")

 if a.r4b:
  out=t/"r4b";run(root/"PlayOptix_R4B/build.py",root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4B"].items():compare(out/f,h)
  print("PASS: R4B two outputs exact")

 if a.r4c:
  out=t/"r4c";run(root/"PlayOptix_R4C/build.py",root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4C"].items():compare(out/f,h)
  print("PASS: R4C two outputs exact")

 if a.r4d:
  out=t/"r4d";run(root/"PlayOptix_R4D/build.py",root,out);run(root/"PlayOptix_R4D/diagnostics.py",out)
  for f,h in spec["replay_expected"]["PlayOptix_R4D"].items():compare(out/f,h)
  print("PASS: R4D three outputs exact")

 if a.r4e:
  out=t/"r4e";run(root/"PlayOptix_R4E/build.py",base,root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4E"].items():compare(out/f,h)
  print("PASS: R4E outputs exact")

 if a.r4f:
  out=t/"r4f";run(root/"PlayOptix_R4F/build.py",base,root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4F"].items():compare(out/f,h)
  print("PASS: R4F four outputs exact")

 if a.r4g:
  out=t/"r4g";run(root/"PlayOptix_R4G/build.py",root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4G"].items():compare(out/f,h)
  print("PASS: R4G two outputs exact")

 if a.r4h:
  out=t/"r4h";run(root/"PlayOptix_R4H/build.py",root,out);run(root/"PlayOptix_R4H/timing.py",base,root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4H"].items():compare(out/f,h)
  print("PASS: R4H three outputs exact")

 if a.r4i:
  out=t/"r4i";run(root/"PlayOptix_R4I/build.py",root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4I"].items():compare(out/f,h)
  print("PASS: R4I two outputs exact")

 if a.r4j:
  out=t/"r4j";run(root/"PlayOptix_R4J/build.py",root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R4J"].items():compare(out/f,h)
  print("PASS: R4J two outputs exact")

 if a.r5:
  out=t/"r5";run(root/"PlayOptix_R5/build.py",root,out)
  for f,h in spec["replay_expected"]["PlayOptix_R5"].items():compare(out/f,h)
  print("PASS: R5 three outputs exact")

 if a.r6:
  out=t/"r6";run(root/"PlayOptix_R6/build.py",root,base,out)
  for f,h in spec["replay_expected"]["PlayOptix_R6"].items():compare(out/f,h)
  print("PASS: R6 three outputs exact")

 if a.ax1:
  out=t/"ax1";run(root/"AdvantageX_AX1/build.py",base,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX1"].items():compare(out/f,h)
  print("PASS: AX1 two outputs exact")

 if a.ax1b:
  out=t/"ax1b";run(root/"AdvantageX_AX1B/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX1B"].items():compare(out/f,h)
  print("PASS: AX1B two outputs exact")

 if a.ax2:
  out=t/"ax2";run(root/"AdvantageX_AX2/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX2"].items():compare(out/f,h)
  print("PASS: AX2 two outputs exact")

 if a.ax2b:
  out=t/"ax2b";run(root/"AdvantageX_AX2B/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX2B"].items():compare(out/f,h)
  print("PASS: AX2B two outputs exact")

 if a.ax2c:
  out=t/"ax2c";run(root/"AdvantageX_AX2C/build.py",base,root,out);run(root/"AdvantageX_AX2C/qualify.py",out)
  for f,h in spec["replay_expected"]["AdvantageX_AX2C"].items():compare(out/f,h)
  print("PASS: AX2C seven outputs exact")

 if a.ax3a:
  out=t/"ax3a";run(root/"AdvantageX_AX3A/build.py",base,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX3A"].items():compare(out/f,h)
  print("PASS: AX3A three outputs exact")

 if a.ax3b:
  out=t/"ax3b";run(root/"AdvantageX_AX3B/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX3B"].items():compare(out/f,h)
  print("PASS: AX3B four outputs exact")

 if a.ax3c:
  out=t/"ax3c";run(root/"AdvantageX_AX3C/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX3C"].items():compare(out/f,h)
  print("PASS: AX3C three outputs exact")

 if a.ax3d:
  out=t/"ax3d";run(root/"AdvantageX_AX3D/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX3D"].items():compare(out/f,h)
  print("PASS: AX3D two outputs exact")

 if a.ax3e:
  out=t/"ax3e";run(root/"AdvantageX_AX3E/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX3E"].items():compare(out/f,h)
  print("PASS: AX3E four outputs exact")

 if a.ax3f:
  out=t/"ax3f";run(root/"AdvantageX_AX3F/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX3F"].items():compare(out/f,h)
  print("PASS: AX3F three outputs exact")

 if a.ax4a:
  out=t/"ax4a";run(root/"AdvantageX_AX4A/build.py",root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX4A"].items():compare(out/f,h)
  print("PASS: AX4A two outputs exact")

 if a.ax4b:
  out=t/"ax4b";run(root/"AdvantageX_AX4B/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX4B"].items():compare(out/f,h)
  print("PASS: AX4B two outputs exact")

 if a.ax4c:
  out=t/"ax4c";run(root/"AdvantageX_AX4C/build.py",root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX4C"].items():compare(out/f,h)
  print("PASS: AX4C two outputs exact")

 if a.ax4d:
  out=t/"ax4d";run(root/"AdvantageX_AX4D/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX4D"].items():compare(out/f,h)
  print("PASS: AX4D three outputs exact")

 if a.ax4e:
  out=t/"ax4e";run(root/"AdvantageX_AX4E/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX4E"].items():compare(out/f,h)
  print("PASS: AX4E three outputs exact")

 if a.ax4f:
  out=t/"ax4f";run(root/"AdvantageX_AX4F/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX4F"].items():compare(out/f,h)
  print("PASS: AX4F three outputs exact")

 if a.ax5a:
  out=t/"ax5a";run(root/"AdvantageX_AX5A/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX5A"].items():compare(out/f,h)
  print("PASS: AX5A three outputs exact")

 if a.ax5b:
  out=t/"ax5b";run(root/"AdvantageX_AX5B/build.py",base,root,out)
  run(root/"AdvantageX_AX5B/trajectory.py",out,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX5B"].items():compare(out/f,h)

 if a.ax5c:
  out=t/"ax5c";run(root/"AdvantageX_AX5C/build.py",root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX5C"].items():compare(out/f,h)

 if a.ax5d:
  out=t/"ax5d";run(root/"AdvantageX_AX5D/build.py",root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX5D"].items():compare(out/f,h)

 if a.ax6a:
  out=t/"ax6a";run(root/"AdvantageX_AX6A/build.py",root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6A"].items():compare(out/f,h)

 if a.ax6b:
  out=t/"ax6b";run(root/"AdvantageX_AX6B/build.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6B"].items():compare(out/f,h)

 if a.ax6c:
  out=t/"ax6c";run(root/"AdvantageX_AX6C/build.py",base,root,out);run(root/"AdvantageX_AX6C/validate.py",root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6C"].items():compare(out/f,h)
  print("PASS: AX6C five outputs exact")

 if a.ax6d:
  out=t/"ax6d";run(root/"AdvantageX_AX6D/build.py",base,root,out);run(root/"AdvantageX_AX6D/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6D"].items():compare(out/f,h)
  print("PASS: AX6D five outputs exact")

 if a.ax6e:
  out=t/"ax6e";run(root/"AdvantageX_AX6E/build.py",base,root,out);run(root/"AdvantageX_AX6E/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6E"].items():compare(out/f,h)
  print("PASS: AX6E six outputs exact")

 if a.ax6f:
  out=t/"ax6f";run(root/"AdvantageX_AX6F/build.py",base,root,out);run(root/"AdvantageX_AX6F/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6F"].items():compare(out/f,h)
  print("PASS: AX6F six outputs exact")

 if a.ax6g:
  out=t/"ax6g";run(root/"AdvantageX_AX6G/build.py",base,root,out);run(root/"AdvantageX_AX6G/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6G"].items():compare(out/f,h)
  print("PASS: AX6G six outputs exact")

 if a.ax6h:
  out=t/"ax6h";run(root/"AdvantageX_AX6H/build.py",base,root,out);run(root/"AdvantageX_AX6H/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6H"].items():compare(out/f,h)
  print("PASS: AX6H seven outputs exact")

 if a.ax6i:
  out=t/"ax6i";run(root/"AdvantageX_AX6I/build.py",base,root,out);run(root/"AdvantageX_AX6I/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6I"].items():compare(out/f,h)
  print("PASS: AX6I seven outputs exact")

 if a.ax6j:
  out=t/"ax6j";run(root/"AdvantageX_AX6J/build.py",base,root,out);run(root/"AdvantageX_AX6J/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6J"].items():compare(out/f,h)
  print("PASS: AX6J eight outputs exact")

 if a.ax6k:
  out=t/"ax6k";run(root/"AdvantageX_AX6K/build.py",base,root,out);run(root/"AdvantageX_AX6K/validate.py",base,root,out);run(root/"AdvantageX_AX6K/linkage.py",base,root,out);run(root/"AdvantageX_AX6K/diagnostics.py",out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6K"].items():compare(out/f,h)
  print("PASS: AX6K nine outputs exact")
 if a.ax6l:
  out=t/"ax6l";run(root/"AdvantageX_AX6L/build.py",base,root,out);run(root/"AdvantageX_AX6L/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6L"].items():compare(out/f,h)
  print("PASS: AX6L five outputs exact")
 if a.ax6m:
  out=t/"ax6m";run(root/"AdvantageX_AX6M/build.py",base,root,out);run(root/"AdvantageX_AX6M/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6M"].items():compare(out/f,h)
  print("PASS: AX6M four outputs exact")
 if a.ax6n:
  out=t/"ax6n";run(root/"AdvantageX_AX6N/build.py",base,root,out);run(root/"AdvantageX_AX6N/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6N"].items():compare(out/f,h)
  print("PASS: AX6N three outputs exact")
 if a.s0:
  out=t/"s0";run(root/"AdvantageX_S0/check.py",base,root,out)
  assert json.loads((out/"acceptance.json").read_text())["status"]=="PASS";print("PASS: S0 parallel refit equals AX6M exactly")
 if a.ax6o:
  out=t/"ax6o";run(root/"AdvantageX_AX6O/build.py",base,root,out);run(root/"AdvantageX_AX6O/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6O"].items():compare(out/f,h)
  print("PASS: AX6O five outputs exact")
 if a.ax6p:
  out=t/"ax6p";run(root/"AdvantageX_AX6P/build.py",base,root,out);run(root/"AdvantageX_AX6P/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6P"].items():compare(out/f,h)
  print("PASS: AX6P three outputs exact")
 if a.ax7x:
  out=t/"ax7x";run(root/"AdvantageX_AX7X/build.py",base,root,out);run(root/"AdvantageX_AX7X/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7X"].items():compare(out/f,h)
  print("PASS: AX7X outputs exact")
 if a.ax8j:
  out=t/"ax8j";run(root/"AdvantageX_AX8J/build.py",base,root,out);run(root/"AdvantageX_AX8J/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8J"].items():compare(out/f,h)
  print("PASS: AX8J clock and score exact")
 if a.ax8i:
  out=t/"ax8i";run(root/"AdvantageX_AX8I/build.py",base,root,out);run(root/"AdvantageX_AX8I/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8I"].items():compare(out/f,h)
  print("PASS: AX8I value-added breakdown exact")
 if a.ax8h:
  out=t/"ax8h";run(root/"AdvantageX_AX8H/build.py",base,root,out);run(root/"AdvantageX_AX8H/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8H"].items():compare(out/f,h)
  print("PASS: AX8H zones and inside-out exact")
 if a.ax8g:
  out=t/"ax8g";run(root/"AdvantageX_AX8G/build.py",base,root,out);run(root/"AdvantageX_AX8G/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8G"].items():compare(out/f,h)
  print("PASS: AX8G dribbling exact")
 if a.ax8f:
  out=t/"ax8f";run(root/"AdvantageX_AX8F/build.py",base,root,out);run(root/"AdvantageX_AX8F/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8F"].items():compare(out/f,h)
  print("PASS: AX8F general value added exact")
 if a.ax8e:
  out=t/"ax8e";run(root/"AdvantageX_AX8E/build.py",base,root,out);run(root/"AdvantageX_AX8E/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8E"].items():compare(out/f,h)
  print("PASS: AX8E spacing value exact")
 if a.ax8d:
  out=t/"ax8d";run(root/"AdvantageX_AX8D/build.py",base,root,out);run(root/"AdvantageX_AX8D/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8D"].items():compare(out/f,h)
  print("PASS: AX8D spacing and screens exact")
 if a.ax8c:
  out=t/"ax8c";run(root/"AdvantageX_AX8C/build.py",base,root,out);run(root/"AdvantageX_AX8C/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8C"].items():compare(out/f,h)
  print("PASS: AX8C value added exact")
 if a.ax8b:
  out=t/"ax8b";run(root/"AdvantageX_AX8B/build.py",base,root,out);run(root/"AdvantageX_AX8B/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8B"].items():compare(out/f,h)
  print("PASS: AX8B viewer data exact")
 if a.ax8a:
  out=t/"ax8a";run(root/"AdvantageX_AX8A/build.py",base,root,out);run(root/"AdvantageX_AX8A/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX8A"].items():compare(out/f,h)
  print("PASS: AX8A outputs exact")
 if a.ax7z:
  out=t/"ax7z";run(root/"AdvantageX_AX7Z/build.py",base,root,out);run(root/"AdvantageX_AX7Y/viewer_layer.py",base,root,out/"HC"/"AX7Y");run(root/"AdvantageX_AX7Z/validate.py",base,root,out);run(root/"AdvantageX_AX7Z/collect.py",root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7Z"].items():compare(out/f,h)
  print("PASS: AX7Z half-court outputs exact")
 if a.ax7y:
  out=t/"ax7y";run(root/"AdvantageX_AX7Y/build.py",base,root,out);run(root/"AdvantageX_AX7Y/viewer_layer.py",base,root,out);run(root/"AdvantageX_AX7Y/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7Y"].items():compare(out/f,h)
  print("PASS: AX7Y outputs exact")
 if a.ax7f:
  out=t/"ax7f";run(root/"AdvantageX_AX7F/build.py",base,root,out);run(root/"AdvantageX_AX7F/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7F"].items():compare(out/f,h)
  print("PASS: AX7F two outputs exact")
 if a.ax7w:
  out=t/"ax7w";run(root/"AdvantageX_AX7W/build.py",base,root,out);run(root/"AdvantageX_AX7W/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7W"].items():compare(out/f,h)
  print("PASS: AX7W two outputs exact")
 if a.ax7v:
  out=t/"ax7v";run(root/"AdvantageX_AX7V/build.py",base,root,out);run(root/"AdvantageX_AX7V/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7V"].items():compare(out/f,h)
  print("PASS: AX7V three outputs exact")
 if a.ax7e:
  out=t/"ax7e";run(root/"AdvantageX_AX7E/build.py",base,root,out);run(root/"AdvantageX_AX7E/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7E"].items():compare(out/f,h)
  print("PASS: AX7E two outputs exact")
 if a.ax7d:
  out=t/"ax7d";run(root/"AdvantageX_AX7D/build.py",base,root,out);run(root/"AdvantageX_AX7D/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7D"].items():compare(out/f,h)
  print("PASS: AX7D two outputs exact")
 if a.ax7c:
  out=t/"ax7c";run(root/"AdvantageX_AX7C/build.py",base,root,out);run(root/"AdvantageX_AX7C/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7C"].items():compare(out/f,h)
  print("PASS: AX7C three outputs exact")
 if a.ax7b:
  out=t/"ax7b";run(root/"AdvantageX_AX7B/build.py",base,root,out);run(root/"AdvantageX_AX7B/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7B"].items():compare(out/f,h)
  print("PASS: AX7B three outputs exact")
 if a.ax7a:
  out=t/"ax7a";run(root/"AdvantageX_AX7A/build.py",base,root,out);run(root/"AdvantageX_AX7A/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX7A"].items():compare(out/f,h)
  print("PASS: AX7A two outputs exact")
 if a.ax6q:
  out=t/"ax6q";run(root/"AdvantageX_AX6Q/build.py",base,root,out);run(root/"AdvantageX_AX6Q/validate.py",base,root,out)
  for f,h in spec["replay_expected"]["AdvantageX_AX6Q"].items():compare(out/f,h)
  print("PASS: AX6Q two outputs exact")
