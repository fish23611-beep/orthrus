#include <unordered_set>
using Set=std::unordered_set<unsigned long long>;
extern "C" Set* create(){return new Set;}
extern "C" void dispose(Set*p){delete p;}
extern "C" void step(Set*p,int n,int*s,int*d,int*g){
 for(int i=0;i<n;i++){int a=s[i],b=d[i];if(a==b)continue;if(a>b)std::swap(a,b);
 if(p->insert(((unsigned long long)a<<32)|b).second){g[a]++;g[b]++;}}
}
