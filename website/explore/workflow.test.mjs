import test from 'node:test';
import assert from 'node:assert/strict';
import {routeKey, publicUrl, paneKey} from './workflow.mjs';
const origin='https://example.test';
test('demo and normal analysis share one retained workspace',()=>assert.equal(paneKey(new URL('/explore/analyze/?demo=1',origin)),paneKey(new URL('/explore/analyze/',origin))));
test('reload and sharing keep the selected page and account',()=>assert.equal(publicUrl(new URL('/explore/lab/view.html?stage=data&account=4054&seed=2',origin)).href,origin+'/explore/lab/?stage=data&account=4054&seed=2'));
test('overview, errors and notes each have one distinct current-page key',()=>assert.equal(new Set(['','?mode=errors','?mode=notes'].map(q=>routeKey(new URL('/explore/overview/'+q,origin)))).size,3));
test('shell strips only view filename and ui flag, retaining search and anchors',()=>assert.equal(publicUrl(new URL('/explore/overview/view.html?ui=workspace4&mode=errors#review',origin)).href,origin+'/explore/overview/?mode=errors#review'));
test('home document maps to homepage',()=>assert.equal(publicUrl(new URL('/view.html',origin)).href,origin+'/'));
