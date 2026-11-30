import time, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10})
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import *
from sklearn.datasets import load_breast_cancer, load_diabetes
from xgboost import XGBClassifier, XGBRegressor
import shap
F='fig/'; R={}
SEED=42
t0=time.time()
df=pd.read_csv('titanic.csv')
R['raw_shape']=df.shape; R['missing']=df.isna().sum().to_dict(); R['dups']=int(df.duplicated().sum())
tc=time.time()
d=df.copy()
d['Title']=d.Name.str.extract(r',\s*([^\.]+)\.')[0].str.strip()
d['Title']=d.Title.replace({'Mlle':'Miss','Ms':'Miss','Mme':'Mrs'})
d.loc[~d.Title.isin(['Mr','Mrs','Miss','Master']),'Title']='Rare'
d['Age']=d.groupby('Title').Age.transform(lambda s:s.fillna(s.median()))
d['Embarked']=d.Embarked.fillna(d.Embarked.mode()[0])
d['HasCabin']=d.Cabin.notna().astype(int)
d['Deck']=d.Cabin.fillna('U').str[0]
d=d.drop(columns=['Cabin','Ticket','Name','PassengerId'])
R['clean_time']=time.time()-tc
# outliers
q1,q3=d.Fare.quantile([.25,.75]); iqr=q3-q1; R['fare_outliers']=int(((d.Fare<q1-1.5*iqr)|(d.Fare>q3+1.5*iqr)).sum())
# EDA plots
fig,ax=plt.subplots(1,3,figsize=(11,3.4))
d.groupby('Sex').Survived.mean().plot.bar(ax=ax[0],color=['#c0504d','#4f81bd']); ax[0].set_title('Survival rate by Sex'); ax[0].set_ylabel('Rate'); ax[0].tick_params(axis='x',rotation=0)
d.groupby('Pclass').Survived.mean().plot.bar(ax=ax[1],color='#9bbb59'); ax[1].set_title('Survival rate by Pclass'); ax[1].tick_params(axis='x',rotation=0)
ax[2].hist([d[d.Survived==0].Age,d[d.Survived==1].Age],bins=20,stacked=True,label=['Died','Survived'],color=['#c0504d','#4f81bd']); ax[2].set_title('Age distribution'); ax[2].legend()
plt.tight_layout(); plt.savefig(F+'eda.png',dpi=200); plt.close()
R['surv_sex']=d.groupby('Sex').Survived.mean().round(3).to_dict(); R['surv_cls']=d.groupby('Pclass').Survived.mean().round(3).to_dict()
# FE
tf=time.time()
d['FamilySize']=d.SibSp+d.Parch+1; d['IsAlone']=(d.FamilySize==1).astype(int)
d['FarePerPerson']=d.Fare/d.FamilySize; d['LogFare']=np.log1p(d.Fare)
d['AgeBin']=pd.cut(d.Age,[0,12,18,35,60,100],labels=['child','teen','young','adult','senior']).astype(str)
R['fe_time']=time.time()-tf
num=['Age','SibSp','Parch','Fare','FamilySize','IsAlone','FarePerPerson','LogFare','HasCabin','Pclass']
cat=['Sex','Embarked','Title','Deck','AgeBin']
corr=d[num+['Survived']].corr()
fig,ax=plt.subplots(figsize=(7,5.6)); im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns,rotation=60,ha='right'); ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
  for j in range(len(corr)): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=6.5)
plt.colorbar(im); ax.set_title('Correlation heatmap (EDA Agent)'); plt.tight_layout(); plt.savefig(F+'corr.png',dpi=200); plt.close()
X=d[num+cat]; y=d.Survived
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('sc',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
models={'Logistic Regression':LogisticRegression(max_iter=1000,C=1.0),
'Decision Tree':DecisionTreeClassifier(max_depth=5,random_state=SEED),
'K-Nearest Neighbors':KNeighborsClassifier(n_neighbors=9),
'Support Vector Machine':SVC(C=1.0,probability=True,random_state=SEED),
'Random Forest':RandomForestClassifier(n_estimators=300,max_depth=7,random_state=SEED),
'Gradient Boosting':GradientBoostingClassifier(n_estimators=200,learning_rate=0.05,max_depth=3,random_state=SEED),
'XGBoost':XGBClassifier(n_estimators=300,learning_rate=0.05,max_depth=4,subsample=0.9,colsample_bytree=0.8,eval_metric='logloss',random_state=SEED)}
skf=StratifiedKFold(5,shuffle=True,random_state=SEED)
rows=[];pipes={}
for n,m in models.items():
  p=Pipeline([('pre',pre),('m',m)])
  cv=cross_val_score(p,Xtr,ytr,cv=skf,scoring='accuracy')
  s=time.time(); p.fit(Xtr,ytr); tt=time.time()-s
  pr=p.predict(Xte); pb=p.predict_proba(Xte)[:,1]
  rows.append(dict(model=n,cv_mean=cv.mean(),cv_std=cv.std(),acc=accuracy_score(yte,pr),prec=precision_score(yte,pr),rec=recall_score(yte,pr),f1=f1_score(yte,pr),auc=roc_auc_score(yte,pb),time=tt))
  pipes[n]=(p,pb,pr)
res=pd.DataFrame(rows); print(res.round(4).to_string())
R['titanic']=res.to_dict('records')
best=res.sort_values(['f1','auc'],ascending=False).iloc[0].model; R['best']=best
print('BEST',best)
# bar chart
fig,ax=plt.subplots(figsize=(9,3.8)); w=0.2; xs=np.arange(len(res))
for k,(c,l) in enumerate([('acc','Accuracy'),('f1','F1-score'),('auc','ROC-AUC'),('cv_mean','5-fold CV Acc')]):
  ax.bar(xs+(k-1.5)*w,res[c],w,label=l)
ax.set_xticks(xs); ax.set_xticklabels([m.replace(' ','\n',1) for m in res.model],fontsize=8); ax.set_ylim(0.6,0.95); ax.legend(ncol=4,fontsize=8,loc='upper left'); ax.set_title('Model comparison on Titanic test split (ML Agent leaderboard)')
plt.tight_layout(); plt.savefig(F+'models.png',dpi=200); plt.close()
# ROC
fig,ax=plt.subplots(figsize=(5.5,4.6))
for n,(p,pb,pr) in pipes.items():
  fpr,tpr,_=roc_curve(yte,pb); ax.plot(fpr,tpr,label=f'{n} ({auc(fpr,tpr):.3f})')
ax.plot([0,1],[0,1],'k--',lw=0.8); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate'); ax.set_title('ROC curves'); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(F+'roc.png',dpi=200); plt.close()
# CM best
p,pb,pr=pipes[best]; cm=confusion_matrix(yte,pr); R['cm']=cm.tolist()
R['report']=classification_report(yte,pr,target_names=['Not survived','Survived'],digits=3); print(R['report'])
fig,ax=plt.subplots(figsize=(4.2,3.6)); ax.imshow(cm,cmap='Blues')
for i in range(2):
  for j in range(2): ax.text(j,i,cm[i,j],ha='center',va='center',fontsize=14,color='white' if cm[i,j]>cm.max()/2 else 'black')
ax.set_xticks([0,1]); ax.set_xticklabels(['Pred 0','Pred 1']); ax.set_yticks([0,1]); ax.set_yticklabels(['True 0','True 1']); ax.set_title(f'Confusion matrix – {best}')
plt.tight_layout(); plt.savefig(F+'cm.png',dpi=200); plt.close()
# SHAP on XGBoost
xp=pipes['XGBoost'][0]; Xt=xp.named_steps['pre'].transform(Xte); 
Xt=Xt.toarray() if hasattr(Xt,'toarray') else Xt
fn=[f.replace('num__','').replace('cat__','') for f in xp.named_steps['pre'].get_feature_names_out()]
ex=shap.TreeExplainer(xp.named_steps['m']); sv=ex.shap_values(Xt)
imp=pd.Series(np.abs(sv).mean(0),index=fn).sort_values(ascending=False); R['shap_top']=imp.head(10).round(4).to_dict(); print(imp.head(10))
plt.figure(); shap.summary_plot(sv,Xt,feature_names=fn,max_display=12,show=False); plt.gcf().set_size_inches(7,4.8); plt.title('SHAP summary (Explainability Agent, XGBoost)'); plt.tight_layout(); plt.savefig(F+'shap.png',dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(6.5,3.8)); imp.head(12)[::-1].plot.barh(ax=ax,color='#4f81bd'); ax.set_title('Global feature importance (mean |SHAP|)'); ax.set_xlabel('mean |SHAP value|'); plt.tight_layout(); plt.savefig(F+'shapbar.png',dpi=200); plt.close()
# local explanation passenger 0
i0=0; R['local']={'pred':float(xp.predict_proba(Xte.iloc[[i0]])[0,1]),'row':Xte.iloc[i0][['Sex','Pclass','Age','Title','Fare']].astype(str).to_dict(),'contrib':pd.Series(sv[i0],index=fn).sort_values(key=abs,ascending=False).head(5).round(3).to_dict(),'base':float(ex.expected_value)}
print(R['local'])
# breast cancer
Xb,yb=load_breast_cancer(return_X_y=True); rows=[]
for n,m in [('Logistic Regression',LogisticRegression(max_iter=5000)),('Random Forest',RandomForestClassifier(300,random_state=SEED)),('SVM (RBF)',SVC(probability=True,random_state=SEED)),('XGBoost',XGBClassifier(n_estimators=300,learning_rate=0.05,max_depth=3,eval_metric='logloss',random_state=SEED))]:
  p=Pipeline([('sc',StandardScaler()),('m',m)]); a,b,c,dd=train_test_split(Xb,yb,test_size=0.2,stratify=yb,random_state=SEED)
  p.fit(a,c); pr=p.predict(b); pb=p.predict_proba(b)[:,1]
  rows.append(dict(model=n,acc=accuracy_score(dd,pr),prec=precision_score(dd,pr),rec=recall_score(dd,pr),f1=f1_score(dd,pr),auc=roc_auc_score(dd,pb)))
R['bc']=rows; print(pd.DataFrame(rows).round(4))
# diabetes regression
Xd,yd=load_diabetes(return_X_y=True); rows=[]
a,b,c,dd=train_test_split(Xd,yd,test_size=0.2,random_state=SEED)
for n,m in [('Linear Regression',LinearRegression()),('Ridge',Ridge(1.0)),('Random Forest',RandomForestRegressor(300,random_state=SEED)),('Gradient Boosting',GradientBoostingRegressor(random_state=SEED)),('XGBoost',XGBRegressor(n_estimators=300,learning_rate=0.03,max_depth=3,random_state=SEED))]:
  m.fit(a,c); pr=m.predict(b); rows.append(dict(model=n,mae=mean_absolute_error(dd,pr),rmse=mean_squared_error(dd,pr)**0.5,r2=r2_score(dd,pr)))
R['diab']=rows; print(pd.DataFrame(rows).round(3))
# latency of prediction
p=pipes[best][0]; s=time.time()
for _ in range(200): p.predict(Xte.iloc[[0]])
R['latency_ms']=(time.time()-s)/200*1000
R['total_time']=time.time()-t0
print('latency',R['latency_ms'],'total',R['total_time'])
json.dump(R,open('results.json','w'),indent=1,default=str)
