import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch
plt.rcParams['font.family']='DejaVu Sans'
def box(ax,x,y,w,h,t,fc='#dbe8f6',ec='#1f4e79',fs=9,bold=False,r=0.02):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle=f'round,pad=0.004,rounding_size={r}',fc=fc,ec=ec,lw=1.3))
    ax.text(x,y,t,ha='center',va='center',fontsize=fs,weight='bold' if bold else 'normal',wrap=True)
def arr(ax,x1,y1,x2,y2,c='#333',ls='-',lw=1.2,txt=None):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=11,color=c,lw=lw,linestyle=ls))
    if txt: ax.text((x1+x2)/2+0.01,(y1+y2)/2,txt,fontsize=7.5,color='#444')
def dia(ax,x,y,w,h,t,fs=8.5):
    ax.add_patch(Polygon([(x,y+h/2),(x+w/2,y),(x,y-h/2),(x-w/2,y)],fc='#fde9d9',ec='#c0504d',lw=1.3)); ax.text(x,y,t,ha='center',va='center',fontsize=fs)
def new(w,h):
    f,ax=plt.subplots(figsize=(w,h)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off'); return f,ax

# 1 BLOCK DIAGRAM
f,ax=new(11.5,8.2)
ax.text(0.5,0.975,'Block Diagram – Multi-Agent Autonomous AI Data Scientist',ha='center',fontsize=12,weight='bold')
box(ax,0.5,0.91,0.9,0.06,'PRESENTATION LAYER:  Web UI (React, optional)  |  Chat Window  |  Dashboard  |  REST Clients',fc='#e2efda',ec='#548235',fs=9,bold=True)
box(ax,0.5,0.825,0.9,0.05,'API GATEWAY (FastAPI):  /auth  /upload  /connect  /pipeline/run  /chat  /report  /predict   (JWT authentication)',fc='#fff2cc',ec='#bf9000',fs=8.5)
arr(ax,0.5,0.88,0.5,0.85); 
box(ax,0.5,0.735,0.6,0.07,'ORCHESTRATOR AGENT (Planner + Scheduler)\nbuilds task DAG, dispatches agents, retries, tracks state',fc='#f4b183',ec='#843c0c',fs=9,bold=True)
arr(ax,0.5,0.80,0.5,0.77)
ag=['Ingestion\nAgent','Cleaning\nAgent','EDA\nAgent','Feature Eng.\nAgent','ML\nAgent','XAI\nAgent','Chat (NLP)\nAgent','Report\nAgent','Deployment\nAgent']
xs=[0.07+i*0.1075 for i in range(9)]
for i,(x,a) in enumerate(zip(xs,ag)):
    box(ax,x,0.565,0.1,0.11,f'A{i+1}\n'+a,fs=7.6)
    arr(ax,0.5,0.70,x,0.617,c='#843c0c',lw=0.8)
ax.text(0.5,0.635,'agent message bus (task / result / error messages, JSON)',ha='center',fontsize=7.5,style='italic',color='#555')
box(ax,0.5,0.43,0.9,0.07,'SHARED CONTEXT & MEMORY LAYER\nDataset profile  •  cleaning log  •  feature schema  •  model leaderboard  •  SHAP values  •  chat history',fc='#ededed',ec='#595959',fs=8.5)
for x in xs: arr(ax,x,0.515,x,0.467,c='#595959',lw=0.7)
for x,t,c in [(0.13,'Data Sources\nCSV / Excel / JSON\nMySQL / PostgreSQL / SQLite','#deebf7'),(0.37,'Artifact Store\nparquet files, plots,\nPDF / HTML reports','#deebf7'),(0.61,'Model Registry\njoblib models + metadata\n(version, metrics)','#deebf7'),(0.86,'LLM API\nintent parsing, SQL / pandas\ncode, narrative insights','#e4dfec')]:
    box(ax,x,0.265,0.21,0.11,t,fc=c,ec='#2f5597',fs=8.2)
    arr(ax,x,0.395,x,0.322,c='#2f5597',lw=0.9)
box(ax,0.5,0.1,0.9,0.07,'Core libraries:  Python 3.11 • pandas • NumPy • scikit-learn • XGBoost • SHAP / LIME • matplotlib / Plotly • SQLAlchemy • joblib • Uvicorn',fc='#f2f2f2',ec='#7f7f7f',fs=8)
plt.savefig('fig/block.png',dpi=200,bbox_inches='tight'); plt.close()

# 2 FLOWCHART
f,ax=plt.subplots(figsize=(8.2,11)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
def term(x,y,t): 
    ax.add_patch(FancyBboxPatch((x-0.11,y-0.016),0.22,0.032,boxstyle='round,pad=0.002,rounding_size=0.016',fc='#c6e0b4',ec='#375623',lw=1.3)); ax.text(x,y,t,ha='center',va='center',fontsize=9,weight='bold')
L=0.30; R=0.78; h=0.036; w=0.46
term(L,0.975,'START')
steps=[(L,0.925,'1. User Login (JWT)'),(L,0.872,'2. Upload Dataset / Connect Database'),]
for x,y,t in steps: box(ax,x,y,w,h,t,fs=8.5)
arr(ax,L,0.959,L,0.942); arr(ax,L,0.908,L,0.889)
dia(ax,L,0.805,0.30,0.065,'3. Data Validation\nschema & size OK?')
arr(ax,L,0.855,L,0.838)
box(ax,R,0.805,0.26,0.045,'Show validation errors\nask user to fix file',fc='#fde9d9',ec='#c0504d',fs=8)
arr(ax,L+0.15,0.805,R-0.13,0.805,txt='No'); arr(ax,R,0.8275,R,0.872,c='#c0504d'); arr(ax,R,0.872,L+w/2,0.872,c='#c0504d')
seq=[(0.735,'4. Data Cleaning Agent\n(impute, de-duplicate, outliers, types)'),(0.675,'5. EDA Agent (statistics, charts, correlations)'),(0.615,'6. Feature Engineering Agent\n(encode, scale, derive, select)'),(0.555,'7. Machine Learning Agent\n(train candidate models + CV + tuning)'),(0.495,'8. Model Evaluation (leaderboard)')]
arr(ax,L,0.7725,L,0.752,txt='Yes')
for k,(y,t) in enumerate(seq):
    box(ax,L,y,w,0.042 if '\n' in t else h,t,fs=8)
    if k<len(seq)-1: arr(ax,L,y-0.021,L,seq[k+1][0]+0.021)
dia(ax,L,0.425,0.30,0.065,'Best score ≥\ntarget threshold?')
arr(ax,L,0.478,L,0.458)
box(ax,R,0.555,0.26,0.05,'Hyper-parameter search /\nadd features (max 3 loops)',fc='#fde9d9',ec='#c0504d',fs=8)
arr(ax,L+0.15,0.425,R,0.425,c='#c0504d',txt='No'); arr(ax,R,0.425,R,0.53,c='#c0504d'); arr(ax,R-0.13,0.555,L+w/2,0.555,c='#c0504d')
seq2=[(0.355,'9. Explainable AI Agent (SHAP / LIME)'),(0.30,'10. Conversational AI Agent (Chat with Data)'),(0.245,'11. Business Insight Generation'),(0.19,'12. Dashboard & Visualization'),(0.135,'13. Report Generation (PDF / HTML)'),(0.08,'14. Prediction API Deployment (/predict)')]
arr(ax,L,0.3925,L,0.372,txt='Yes')
for k,(y,t) in enumerate(seq2):
    box(ax,L,y,w,h,t,fs=8)
    if k<len(seq2)-1: arr(ax,L,y-0.017,L,seq2[k+1][0]+0.017)
term(L,0.025,'END'); arr(ax,L,0.063,L,0.041)
box(ax,R,0.30,0.26,0.05,'User question loop:\nNL query → answer / chart',fc='#e4dfec',ec='#7030a0',fs=8)
arr(ax,L+w/2,0.30,R-0.13,0.30,c='#7030a0'); 
plt.savefig('fig/flow.png',dpi=200,bbox_inches='tight'); plt.close()

# 3 SEQUENCE DIAGRAM
f,ax=new(10,6.4)
parts=['User','FastAPI','Orchestrator','Cleaning','EDA/FE','ML Agent','XAI Agent','Report']
X=[0.06+i*0.125 for i in range(8)]
for x,p in zip(X,parts):
    box(ax,x,0.95,0.11,0.06,p,fc='#dbe8f6',fs=8.5,bold=True); ax.plot([x,x],[0.92,0.03],'--',color='#999',lw=0.8)
msgs=[(0,1,'POST /pipeline/run'),(1,2,'create job(dataset_id)'),(2,3,'clean(task)'),(3,2,'cleaned + log',1),(2,4,'profile & engineer'),(4,2,'feature schema',1),(2,5,'train_and_select'),(5,2,'leaderboard + best',1),(2,6,'explain(best_model)'),(6,2,'SHAP values',1),(2,7,'build_report'),(7,2,'report.pdf',1),(2,1,'job status = DONE',1),(1,0,'200 OK {job_id, url}',1)]
y=0.87
for m in msgs:
    a,b,t=m[0],m[1],m[2]; ret=len(m)>3
    arr(ax,X[a],y,X[b],y,c='#c55a11' if ret else '#1f4e79',ls='--' if ret else '-')
    ax.text((X[a]+X[b])/2,y+0.012,t,ha='center',fontsize=7.5)
    y-=0.06
ax.set_title('Sequence diagram – one autonomous pipeline run',fontsize=11,weight='bold')
plt.savefig('fig/seq.png',dpi=200,bbox_inches='tight'); plt.close()

# 4 USE CASE
f,ax=new(9,6)
ax.add_patch(FancyBboxPatch((0.25,0.04),0.5,0.9,boxstyle='round,pad=0.01',fc='#fbfbfb',ec='#444'))
ax.text(0.5,0.91,'AI Data Scientist Platform',ha='center',weight='bold')
uc=['Login / Register','Upload dataset / connect DB','Run autonomous pipeline','View EDA dashboard','Compare models','View explanations (SHAP)','Chat with data','Download report','Call prediction API']
for i,u in enumerate(uc):
    yy=0.84-i*0.088; ax.add_patch(matplotlib.patches.Ellipse((0.5,yy),0.36,0.065,fc='#dbe8f6',ec='#1f4e79')); ax.text(0.5,yy,u,ha='center',va='center',fontsize=8.5)
    if i<8: ax.plot([0.12,0.32],[0.5,yy],color='#666',lw=0.7)
    if i in (2,4,5,6,8): ax.plot([0.88,0.68],[0.5 if i!=8 else 0.2,yy],color='#666',lw=0.7)
for x,y,t in [(0.1,0.5,'Analyst /\nStudent'),(0.9,0.5,'LLM\nService'),(0.9,0.2,'External\nApplication')]:
    ax.add_patch(plt.Circle((x,y+0.09),0.025,fc='white',ec='k')); ax.plot([x,x],[y+0.065,y+0.01],'k'); ax.plot([x-0.03,x+0.03],[y+0.045,y+0.045],'k'); ax.plot([x,x-0.025],[y+0.01,y-0.03],'k'); ax.plot([x,x+0.025],[y+0.01,y-0.03],'k'); ax.text(x,y-0.08,t,ha='center',fontsize=8.5)
ax.set_title('Use-case diagram',fontsize=11,weight='bold')
plt.savefig('fig/usecase.png',dpi=200,bbox_inches='tight'); plt.close()

# 5 DFD level 1
f,ax=new(10,5.2)
box(ax,0.08,0.5,0.12,0.12,'User',fc='#e2efda',ec='#548235',bold=True)
P=[(0.3,0.78,'1.0 Ingest &\nValidate'),(0.3,0.5,'2.0 Clean &\nProfile'),(0.3,0.22,'3.0 Engineer\nFeatures'),(0.6,0.22,'4.0 Train &\nEvaluate'),(0.6,0.5,'5.0 Explain &\nInsight'),(0.6,0.78,'6.0 Chat /\nReport / Serve')]
for x,y,t in P: ax.add_patch(plt.Circle((x,y),0.085,fc='#fff2cc',ec='#bf9000',lw=1.3)); ax.text(x,y,t,ha='center',va='center',fontsize=8)
for a,b in [(0,1),(1,2),(2,3),(3,4),(4,5)]:
    (x1,y1,_),(x2,y2,_)=P[a],P[b]; arr(ax,x1+(x2-x1)*0.35,y1+(y2-y1)*0.35,x1+(x2-x1)*0.65,y1+(y2-y1)*0.65)
arr(ax,0.14,0.55,0.23,0.74,txt='raw file'); arr(ax,0.52,0.82,0.14,0.56,c='#548235'); ax.text(0.3,0.93,'answers, charts, report, predictions',fontsize=7.5,color='#548235')
for y,t in [(0.78,'D1 Raw & clean data'),(0.5,'D2 Metadata & logs'),(0.22,'D3 Model registry')]:
    ax.plot([0.8,0.97],[y+0.04,y+0.04],'k',lw=1); ax.plot([0.8,0.97],[y-0.04,y-0.04],'k',lw=1); ax.text(0.885,y,t,ha='center',va='center',fontsize=8)
arr(ax,0.685,0.78,0.8,0.78); arr(ax,0.685,0.5,0.8,0.5); arr(ax,0.685,0.22,0.8,0.22)
ax.set_title('Level-1 Data Flow Diagram',fontsize=11,weight='bold')
plt.savefig('fig/dfd.png',dpi=200,bbox_inches='tight'); plt.close()

# 6 Deployment
f,ax=new(10,4.4)
box(ax,0.1,0.5,0.15,0.3,'Browser\n(React UI)\n/ Postman',fc='#e2efda',ec='#548235')
ax.add_patch(FancyBboxPatch((0.25,0.08),0.5,0.84,boxstyle='round,pad=0.01',fc='#f7f9fc',ec='#1f4e79',ls='--')); ax.text(0.5,0.88,'Docker host / cloud VM',ha='center',fontsize=9,weight='bold')
box(ax,0.36,0.6,0.16,0.18,'Uvicorn +\nFastAPI app\n(4 workers)')
box(ax,0.62,0.6,0.18,0.18,'Agent workers\n(background tasks /\nthread pool)')
box(ax,0.36,0.25,0.16,0.14,'SQLite / Postgres\n(users, jobs)',fc='#ededed',ec='#595959')
box(ax,0.62,0.25,0.18,0.14,'/artifacts volume\n(data, models, reports)',fc='#ededed',ec='#595959')
box(ax,0.9,0.5,0.15,0.3,'LLM API\n(HTTPS)',fc='#e4dfec',ec='#7030a0')
arr(ax,0.175,0.5,0.28,0.58,txt='HTTPS'); arr(ax,0.44,0.6,0.53,0.6); arr(ax,0.36,0.51,0.36,0.32); arr(ax,0.62,0.51,0.62,0.32); arr(ax,0.71,0.62,0.825,0.55)
ax.set_title('Deployment view',fontsize=11,weight='bold')
plt.savefig('fig/deploy.png',dpi=200,bbox_inches='tight'); plt.close()
print('ok')
