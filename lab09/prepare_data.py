import os; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
HERE=os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd, re, pickle, json, warnings
warnings.filterwarnings("ignore")
from bs4 import BeautifulSoup
import nltk; nltk.download('stopwords',quiet=True)
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

df=pd.read_csv(os.path.join(HERE,"data","Reviews.csv"),nrows=30000)
n0=len(df)
df=df[["Summary","Text"]]
df.drop_duplicates(subset=["Text"],inplace=True); df.dropna(axis=0,inplace=True)
n1=len(df)

cm={"ain't":"is not","aren't":"are not","can't":"cannot","'cause":"because","could've":"could have","couldn't":"could not","didn't":"did not","doesn't":"does not","don't":"do not","hadn't":"had not","hasn't":"has not","haven't":"have not","he'd":"he would","he'll":"he will","he's":"he is","how'd":"how did","how'll":"how will","how's":"how is","i'd":"i would","i'll":"i will","i'm":"i am","i've":"i have","isn't":"is not","it'd":"it would","it'll":"it will","it's":"it is","let's":"let us","ma'am":"madam","mightn't":"might not","might've":"might have","must've":"must have","mustn't":"must not","needn't":"need not","shan't":"shall not","she'd":"she would","she'll":"she will","she's":"she is","should've":"should have","shouldn't":"should not","that'd":"that would","that's":"that is","there's":"there is","they'd":"they would","they'll":"they will","they're":"they are","they've":"they have","wasn't":"was not","we'd":"we would","we'll":"we will","we're":"we are","we've":"we have","weren't":"were not","what's":"what is","where's":"where is","who's":"who is","won't":"will not","would've":"would have","wouldn't":"would not","y'all":"you all","you'd":"you would","you'll":"you will","you're":"you are","you've":"you have"}
sw=set(stopwords.words("english"))
def cleaner(t,num):
    s=t.lower(); s=BeautifulSoup(s,"lxml").text
    s=re.sub(r"\([^)]*\)","",s); s=re.sub('"',"",s)
    s=" ".join([cm[w] if w in cm else w for w in s.split(" ")])
    s=re.sub(r"'s\b","",s); s=re.sub("[^a-zA-Z]"," ",s)
    toks=[w for w in s.split() if w not in sw] if num==0 else s.split()
    return " ".join([w for w in toks if len(w)>1]).strip()
df["Cleaned_Text"]=[cleaner(t,0) for t in df["Text"]]
df["Cleaned_Summary"]=[cleaner(t,1) for t in df["Summary"]]
df["Cleaned_Summary"].replace("",np.nan,inplace=True); df.dropna(axis=0,inplace=True)
n2=len(df)

tw=df["Cleaned_Text"].str.split().apply(len); sw_=df["Cleaned_Summary"].str.split().apply(len)
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
ax[0].hist(tw,bins=30,color="#4f7cff"); ax[0].axvline(35,color="red",ls="--"); ax[0].set_title("Review length (words)")
ax[1].hist(sw_,bins=30,color="#7a5cff"); ax[1].axvline(8,color="red",ls="--"); ax[1].set_title("Summary length (words)")
os.makedirs(os.path.join(HERE,"figures"),exist_ok=True)
plt.tight_layout(); plt.savefig(os.path.join(HERE,"figures","length_distribution.png"),dpi=120)
MT,MS=35,8
cov_t=float((tw<=MT).mean()); cov_s=float((sw_<=MS).mean()); both=float(((tw<=MT)&(sw_<=MS)).mean())

keep=(tw<=MT)&(sw_<=MS)
d=pd.DataFrame({"text":df["Cleaned_Text"][keep].values,"summary":df["Cleaned_Summary"][keep].values})
d["summary"]=d["summary"].apply(lambda x:"sostok "+x+" eostok")
X_train,X_test,y_train,y_test=train_test_split(d["text"].values,d["summary"].values,test_size=0.2,random_state=0,shuffle=True)

def rare(tok,th):
    c=t=f=tf_=0
    for k,v in tok.word_counts.items():
        t+=1; tf_+=v
        if v<th: c+=1; f+=v
    return t,c,100*c/t,100*f/tf_
xt=Tokenizer(); xt.fit_on_texts(list(X_train)); xT,xc,xp,xcov=rare(xt,4)
x_tokenizer=Tokenizer(num_words=xT-xc); x_tokenizer.fit_on_texts(list(X_train))
yt=Tokenizer(); yt.fit_on_texts(list(y_train)); yT,yc,yp,ycov=rare(yt,6)
y_tokenizer=Tokenizer(num_words=yT-yc); y_tokenizer.fit_on_texts(list(y_train))
X_voc=x_tokenizer.num_words+1; y_voc=y_tokenizer.num_words+1
ytr=pad_sequences(y_tokenizer.texts_to_sequences(y_train),maxlen=MS,padding="post")
yte=pad_sequences(y_tokenizer.texts_to_sequences(y_test),maxlen=MS,padding="post")
deg_tr=int(sum(1 for r in ytr if (r!=0).sum()==2)); deg_te=int(sum(1 for r in yte if (r!=0).sum()==2))

pickle.dump(x_tokenizer,open(os.path.join(HERE,"x_tokenizer.pkl"),"wb")); pickle.dump(y_tokenizer,open(os.path.join(HERE,"y_tokenizer.pkl"),"wb"))
stats=dict(rows_read=n0,after_dedup_dropna=n1,after_cleaning=n2,
 text_cov_le35=cov_t,summary_cov_le8=cov_s,both_within=both,truncated_or_dropped_pct=100*(1-both),
 kept_pairs=int(keep.sum()),train=len(X_train),test=len(X_test),
 x_vocab_total=xT,x_rare=xc,x_rare_pct_vocab=xp,x_rare_coverage=xcov,X_voc=X_voc,
 y_vocab_total=yT,y_rare=yc,y_rare_pct_vocab=yp,y_rare_coverage=ycov,y_voc=y_voc,
 degenerate_train=deg_tr,degenerate_test=deg_te)
json.dump(stats,open(os.path.join(HERE,"stats.json"),"w"),indent=1); print(json.dumps(stats,indent=1))
