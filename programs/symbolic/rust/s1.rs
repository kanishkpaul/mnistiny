type F=f64;fn main(){let mut w=vec![];let a=|i|"0$=Z{kE$
1!{
14##}}zzv
23\"&`pfgiv
2)#CD{d[JUm
23\"/Lxxw
23\"/Vqyehw
2 \"7Txxw
33##8ITWs{
3 &&JJb~zn
33\"9LILl}e
3 \"8JIUksy
4 QQbb_$$}
4 <<MMK##}
4!GGMML$$}
5'**<<Lbje
5$!!IWv}oo
5'**F@btzn
5'++I@`rp
6,G{~u`[{
6(o{vMCg
6&\"Qo}lV\\
7(11q
7F $$z
7(%%||UURRc
72 &&{{LLGGO
8$*3Ik}]K$
87!2Hl~yRL:7
8&\"3Jk}fT&
90->V0D~z
9$!4K6$B|
90\"3IM00~
9$!>I7$$~".lines().nth(i%33).unwrap().as_bytes();for c in[(0..2561328).map(|j|{let d=a(j/784);((1.9-(10..d.len()*10-9).map(|k|{let p=|c:F|(0..10).map(|n|{let s=d[(k+n)/10] as F;s%c/5.+c/36.*((j/25872)as F*s+c).cos()}).sum::<F>();(p(10.)+4.-(j%28)as F).hypot(p(128.)/10.-(j/28%28)as F)}).fold(9.,F::min))*2e2)as u8}).collect(),std::fs::read("/dev/stdin").unwrap()].concat().chunks(784){let s=|p,q|(0..784).map(|j|c[j]as F*(j as F).powi(p)*((j%28)as F).powi(q)).sum();let t:F=s(0,0);let e=s(1,0)/t;let m=s(0,1)/t;let v=s(2,0)/t-e*e;let k=(s(1,1)/t-e*m)/v;let r=((s(0,2)/t-m*m)/v-k*k+3e-4).sqrt();let mut o=[0.;999];for j in 28..756usize{let g=|n|c[j+n]as F-c[j-n]as F;let x=g(1)*r;let y=g(1)*k+g(28)/28.;let t=j as F;for q in 0..999{let p=q as F;o[q]+=x.hypot(y)*(13.*((y.atan2(x)+p).cos()+((t%28.-m-k*(t-e))/r/v.sqrt()+p*p).cos()+((t-e)/v.sqrt()+p/9.).cos())-39.).exp()}}if w.len()<3267{w.push(o.map(|v|v/o.iter().sum::<F>()))}else{println!("{}",(0..10).max_by_key(|d|(0..3267).filter(|i|a(*i)[0]-48==*d).map(|i|(0..999).map(|j|(w[i][j]*o[j]).sqrt()).sum::<F>().powi(30)).sum::<F>().to_bits()).unwrap())}}}