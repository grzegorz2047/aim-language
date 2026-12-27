/* Porównanie 16 cech na wejściach w polskim profilu. Słownik generuje profil.py. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

typedef struct { const char *word; unsigned mask; } Entry;
#include "dictionary.h"

static unsigned lookup(const char *w) {
    size_t a=0, b=sizeof(dict)/sizeof(dict[0]);
    while (a<b) {
        size_t mid=(a+b)/2;
        int cmp=strcmp(w,dict[mid].word);
        if (!cmp) return dict[mid].mask;
        if (cmp<0) b=mid;
        else a=mid+1;
    }
    return 0;
}

/* Poprawne UTF-8 z generatora. 128..136 oznaczają ą ć ę ł ń ó ś ż ź. */
static size_t decode(const unsigned char *p, unsigned char *out) {
    const unsigned upper[] = {260,262,280,321,323,211,346,379,377};
    const unsigned lower[] = {261,263,281,322,324,243,347,380,378};
    size_t n=0;
    while (*p && *p!='\n' && *p!='\r') {
        unsigned c=*p++;
        if (c>=192) {
            unsigned more=c<224 ? 1 : c<240 ? 2 : 3;
            c &= 127u>>(more+1);
            while (more-- && *p) c=c*64 + (*p++ & 63);
        }
        if (c>='A' && c<='Z') c+='a'-'A';
        if (c>=128) {
            /* Złożenia w profilu NFD polskich wyrazów użytych w próbie. */
            if (n && (c==769 || c==775 || c==808)) {
                /* Obce é w próbie granic, po NFC jest separatorem. */
                if (c==769 && out[n-1]=='e') {out[n-1]=' '; continue;}
                const char *src = c==769 ? "cnosz" : c==775 ? "z" : "ae";
                const char *idx = c==769 ? "14568" : c==775 ? "7" : "02";
                const char *at=strchr(src, out[n-1]);
                if (at) {out[n-1]=(unsigned char)(128+idx[at-src]-'0'); continue;}
            }
            unsigned code=32;
            for (unsigned j=0;j<9;j++) if (c==upper[j] || c==lower[j]) code=128+j;
            c=code;
        }
        out[n++]=(unsigned char)c;
    }
    return n;
}
static int digit(unsigned x) {return x>='0' && x<='9';}
static int letter(unsigned x) {return (x>='a' && x<='z') || (x>=128 && x<=136);}
static int bound(unsigned x) {return digit(x) || letter(x) || x=='_';}

static int numeric(const unsigned char *s, size_t n, size_t i) {
    if (i && bound(s[i-1])) return 0;
    unsigned first=s[i++]-'0';
    if (i<n && digit(s[i])) first=first*10+s[i++]-'0';
    if (i+1>=n) return 0;
    unsigned sep=s[i++];
    if (!digit(s[i])) return 0;
    unsigned second=s[i++]-'0';
    int two=(i<n && digit(s[i]));
    if (two) second=second*10+s[i++]-'0';
    if (i<n && bound(s[i])) return 0;
    if (sep==':') return two && first<24 && second<60;
    /* Rok jest opcjonalny. Wystarczy sam poprawny fragment dzień/miesiąc. */
    return (sep=='.' || sep=='/') && first>=1 && first<=31 && second>=1 && second<=12;
}
static unsigned flags(const unsigned char *s, size_t n) {
    unsigned mask=0, first=1;
    for (size_t i=0;i<n;) {
        if (letter(s[i])) {
            size_t a=i++;
            while (i<n && letter(s[i])) ++i;
            if (i-a>=4 && s[i-1]==129) mask |= 4096;
            if (i-a<128) {
                char word[128];
                memcpy(word,s+a,i-a); word[i-a]=0;
                mask |= lookup(word) & (first ? 65535u : ~2u);
            }
            first=0;
        } else {
            if (s[i]=='?') mask|=1;
            if (digit(s[i]) && numeric(s,n,i)) mask |= 2048;
            ++i;
        }
    }
    return mask;
}
int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    if (argc!=2) return 2;
    FILE *f=fopen(argv[1],"rb");
    if (!f) return 3;
    unsigned char line[2048], text[2048];
    while (fgets((char *)line,sizeof(line),f)) {
        if (!strchr((char *)line,'\n')) return 4;
        unsigned r=flags(text,decode(line,text));
        putchar(r&255); putchar(r>>8);
    }
    int failed=ferror(f) || fflush(stdout);
    fclose(f);
    return failed?5:0;
}
