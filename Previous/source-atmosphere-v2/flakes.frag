#version 330
in float alpha;
in float warmth;
in vec2 local;
out vec4 frag;
void main(){
    float shape=1.-smoothstep(.18,1.,dot(local,local));
    if(shape<.02)discard;
    vec3 ice=mix(vec3(.88,.94,1.),vec3(1.,.91,.72),warmth*.55);
    frag=vec4(ice,shape*alpha);
}
